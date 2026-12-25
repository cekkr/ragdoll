from __future__ import annotations

import json

from ragdoll import paths
from ragdoll.config import run_config_from_dict
from ragdoll.dataset import build
from ragdoll.finetune import traces
from ragdoll.records import read_records, split_path

SAMPLE = paths.REPO_ROOT / "tests" / "data" / "musique-sample.jsonl"


def build_mix(tmp_path):
    config = run_config_from_dict(
        {
            "name": "mix",
            "kind": "dataset",
            "seed": 1,
            "dataset": {
                "allowed_licences": ["Apache-2.0", "CC-BY-SA-4.0"],
                "kg_path": str(paths.REPO_ROOT / "examples" / "toy-kg.json"),
                "worlds": {"count": 2, "questions": 1},
                "imports": [{"format": "musique", "path": str(SAMPLE)}],
            },
        }
    )
    run_dir, ok = build.build(config)
    assert ok
    return run_dir


def render_config(tmp_path, dataset_dir):
    path = tmp_path / "render.toml"
    path.write_text(f'name = "r"\nkind = "finetune"\n[render]\ndataset_dir = "{dataset_dir}"\n')
    return path


def test_render_mixed_dataset_and_repairs(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    dataset_dir = build_mix(tmp_path)
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    assert {s["kind"] for s in manifest["sources"]} == {"kg_templates", "worlds", "import"}
    assert manifest["source"]["kg_id"] == "toy-brennmoor"

    assert traces.main([str(render_config(tmp_path, dataset_dir))]) == 1  # sample needs repair
    (run_dir,) = (tmp_path / "runs").glob("finetune/*-r")
    report = json.loads((run_dir / "replay.json").read_text())
    failed = {f["record"] for f in report["failures"]}
    assert failed == {"mq.3hop1__911_912_913", "mq.2hop__921_922"}
    assert all("repair" in f for f in report["failures"])
    repairs = [json.loads(line) for line in (run_dir / "repairs.jsonl").read_text().splitlines()]
    assert {p["record"] for p in repairs} == failed and repairs[0]["op"] == "edit"
    assert (run_dir / "drops.jsonl").read_text() == ""

    lines = []
    for split in ("train", "validation", "test"):
        lines += (run_dir / traces.conversations_file(split)).read_text().splitlines()
    conversations = [json.loads(line) for line in lines]
    total = sum(
        len(read_records(split_path(dataset_dir, s))) for s in ("train", "validation", "test")
    )
    assert len(conversations) == total - len(failed)  # failed traces are left out
    assert not failed & {c["record"] for c in conversations}
    for conversation in conversations:
        assert conversation["steps"][-1]["kind"] == "answer"
        for step in conversation["steps"]:
            assert step["messages"][0]["role"] == "system" and step["target"]


def test_replay_rejects_a_trace_whose_query_finds_nothing(tmp_path, monkeypatch):
    from ragdoll.config import PlanningConfig, RetrievalConfig, WorldsConfig
    from ragdoll.dataset.worlds import generate_worlds_records
    from ragdoll.records import Trace, TraceRound

    record = next(
        r
        for r in generate_worlds_records(WorldsConfig(count=1, patterns=("chain",)), seed=2)
        if len(r.trace.rounds) >= 3
    )
    rounds = list(record.trace.rounds)
    wrong = TraceRound(rounds[0].reply, (rounds[1].expect[0],))
    trace = Trace(record.trace.pattern, record.trace.graph, (wrong, *rounds[1:]))
    replay = traces.replay_record(
        record.__class__(**{**record.__dict__, "trace": trace}), RetrievalConfig(), PlanningConfig()
    )
    assert any("did not return" in p for p in replay.problems)


def test_render_refuses_unknown_dataset(tmp_path, capsys):
    assert traces.main([str(render_config(tmp_path, tmp_path / "nope"))]) == 2
    assert "not a dataset directory" in capsys.readouterr().err


def test_drop_patch_is_a_valid_curation_patch(tmp_path):
    from ragdoll.config import WorldsConfig
    from ragdoll.dataset.curate import apply_patches, read_patches
    from ragdoll.dataset.worlds import generate_worlds_records

    records = generate_worlds_records(WorldsConfig(count=1, patterns=("chain",)), seed=2)
    patch = traces.drop_patch(records[0], ["round 1: queries did not return ['x']"])
    path = tmp_path / "drops.jsonl"
    path.write_text(json.dumps(patch) + "\n")
    kept, statuses = apply_patches(records, read_patches(path))
    assert [r.id for r in kept] == [r.id for r in records[1:]]
    assert len(statuses) == 1


def test_render_repair_curate_render_loop(monkeypatch, tmp_path):
    from ragdoll.dataset import curate

    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    dataset_dir = build_mix(tmp_path)
    assert traces.main([str(render_config(tmp_path, dataset_dir))]) == 1
    config = tmp_path / "curate.toml"
    config.write_text(
        'name = "c"\nkind = "dataset"\n[curate]\n'
        f'base_dir = "{dataset_dir}"\nrender_run = "r"\n'
        'allowed_licences = ["Apache-2.0", "CC-BY-SA-4.0"]\n'
    )
    assert curate.main([str(config)]) == 0
    (curated,) = (tmp_path / "runs").glob("dataset/*-c")
    applied = json.loads((curated / "patches.json").read_text())["patches"]
    assert {p["status"] for p in applied} == {"applied"} and len(applied) == 2
    rerender = tmp_path / "render2.toml"
    rerender.write_text(f'name = "r2"\nkind = "finetune"\n[render]\ndataset_dir = "{curated}"\n')
    assert traces.main([str(rerender)]) == 0

    other = tmp_path / "other.toml"  # the render run replayed another dataset
    other.write_text(config.read_text().replace(str(dataset_dir), str(curated)))
    assert curate.main([str(other)]) == 2


def test_replay_rejects_guided_notes_citing_future_items():
    from dataclasses import replace

    from ragdoll.config import PlanningConfig, RetrievalConfig, WorldsConfig
    from ragdoll.dataset.worlds import generate_worlds_records
    from ragdoll.records import TraceRound

    records = generate_worlds_records(WorldsConfig(count=1, patterns=("chain",)), seed=5)
    record = records[0]
    first, *rest = record.trace.rounds
    note = f"The result is already available [{first.expect[0]}]."
    bad = TraceRound({**first.reply, "note": note}, first.expect)
    trace = replace(record.trace, planning_format=2, rounds=(bad, *rest))
    replay = traces.replay_record(replace(record, trace=trace), RetrievalConfig(), PlanningConfig())
    assert any("unseen items" in p for p in replay.problems)


def test_shorter_searches_use_only_the_names_of_the_question():
    assert traces.shorter_searches("Who wrote in the Hall of the Mountain King?") == [
        "Hall of the Mountain King",  # with "wrote" it would be the same search again
    ]
    assert traces.shorter_searches("Where did Mirela Dovan study before the war?") == [
        "Mirela Dovan",
        "Mirela Dovan study",
        "Mirela Dovan war",
    ]
    assert traces.shorter_searches("where is most of the oil found") == []
    assert traces.shorter_searches("who holds the record for the most number 1 hits") == []


def test_a_search_that_misses_is_kept_and_searched_again(tmp_path, monkeypatch):
    from ragdoll.config import PlanningConfig, RetrievalConfig
    from ragdoll.context import ContextBundle
    from ragdoll.dataset.curate import apply_patches, read_patches
    from ragdoll.knowledge import Chunk, KnowledgeGraph, Source
    from ragdoll.records import Provenance, Record, Trace, TraceRound

    source = Source(id="s1", title="Notes", licence="Apache-2.0")
    noise = [
        Chunk(id=f"c{n:02d}", source="s1", text=f"Harbour gate keeper job {n}.")
        for n in range(1, 7)
    ]
    other = [Chunk(id=f"c{n}", source="s1", text=f"Plain filler {n}.") for n in range(20, 40)]
    wanted = Chunk(id="c09", source="s1", text="Kadra worked for many years as a weaver.")
    graph = KnowledgeGraph(id="g", version="1", sources=(source,), chunks=(*noise, *other, wanted))

    def ask(text, expect):
        return TraceRound({"action": "query", "queries": [{"op": "search", "text": text}]}, expect)

    text = "What job did Kadra have, keeper of the harbour gate?"
    record = Record(
        id="mq.x", task_type="query_trace", split="train", group="g", question=text,
        answer="Kadra was a weaver [c09].", answerable=True,
        context=ContextBundle.from_graph(graph, ()),
        provenance=Provenance("t", "1", "t", "Apache-2.0"),
        citations=("c09",), answer_keys=("weaver",),
        trace=Trace("decomposed", graph, (ask(text, ("c09",)), TraceRound({"action": "answer"}))),
    )  # fmt: skip
    settings = RetrievalConfig(), PlanningConfig(query_limit=3, max_rounds=5)
    assert not traces.replay_record(record, *settings).ok
    assert traces.repair_rounds(record, *settings) is None
    rounds = traces.retry_rounds(record, *settings)
    assert [(r.reply.get("queries", [{}])[0].get("text"), r.expect) for r in rounds] == [
        (text, ()),
        ("Kadra", ("c09",)),
        (None, ()),
    ]
    # Without room for a third round the better search replaces the missed one.
    short = traces.retry_rounds(record, settings[0], PlanningConfig(query_limit=3))
    assert [r.expect for r in short] == [("c09",), ()]

    patch = traces.repair_patch(record, rounds, ["missed"], "retry")
    path = tmp_path / "repairs.jsonl"
    path.write_text(json.dumps(patch) + "\n")
    (fixed,), _ = apply_patches([record], read_patches(path))
    assert traces.replay_record(fixed, *settings).ok
    assert fixed.provenance.lineage[-1]["patch"] == "retry.mq.x"
