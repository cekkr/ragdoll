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
                "allowed_licences": ["Apache-2.0", "CC-BY-4.0"],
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

    lines = []
    for split in ("train", "validation", "test"):
        lines += (run_dir / traces.conversations_file(split)).read_text().splitlines()
    conversations = [json.loads(line) for line in lines]
    total = sum(
        len(read_records(split_path(dataset_dir, s))) for s in ("train", "validation", "test")
    )
    assert len(conversations) == total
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
