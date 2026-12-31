from __future__ import annotations

import json
from itertools import islice

import pytest

from ragdoll.config import run_config_from_dict
from ragdoll.finetune import exposure, train
from ragdoll.finetune.exposure import ExposureError
from ragdoll.probes import taught_ids


@pytest.fixture
def world(export_sft):
    """The directory and dataset version of a small SFT export."""
    return export_sft("one", 1)


def test_replays_the_trainers_own_batches(world, fake_train_run):
    sft_dir, version = world
    run = fake_train_run("t", sft_dir, version)
    learned = exposure.exposure(exposure.history(run))
    examples = train.load_sft(sft_dir)[1]["train"]
    batches = list(islice(train.training_batches(examples, 4, 3), 10))
    trained = {e.key.rsplit(":", 1)[0] for b in batches for e in b if e.key.endswith(":1")}
    prompted = {e.key.rsplit(":", 1)[0] for b in batches for e in b}
    records = [r for rs in learned.train.values() for r in rs]
    assert (learned.step, learned.learned) == (10, len(trained))
    assert set(learned.taught) == {
        f for r in records if r.id in trained for f in r.trace.graph.facts if f.id in taught_ids(r)
    }
    assert learned.shown == {f for r in records if r.id in prompted for f in r.trace.graph.facts}
    record = next(r for r in records if r.id in trained)
    steps = [i for i, b in enumerate(batches, 1) for e in b if e.key == f"{record.id}:1"]
    fact = next(f for f in record.trace.graph.facts if f.id in taught_ids(record))
    first, last = learned.taught[fact]
    assert first <= min(steps) and last >= max(steps)


def test_slices_separate_old_new_and_unseen(world, fake_train_run):
    sft_dir, version = world
    run = fake_train_run("t", sft_dir, version)
    learned = exposure.exposure(exposure.history(run, 10))
    recent = learned.recent_from(0.3)
    assert recent == 8
    old = [f for f, (_, last) in learned.taught.items() if last < recent]
    new = [f for f, (first, _) in learned.taught.items() if first >= recent]
    held = [f for rs in learned.held_out.values() for r in rs for f in r.trace.graph.facts]
    assert old and new and held
    assert learned.slice_of(old[:2], recent) == "old"
    assert learned.slice_of([old[0], new[0]], recent) == "new"
    assert learned.slice_of(held[:2], recent) == "unseen"
    assert learned.slice_of([old[0], held[0]], recent) is None
    # Taught early and again lately: neither old nor new.
    learned.taught[old[0]] = (1, 9)
    assert learned.slice_of([old[0]], recent) is None


def test_steps_and_missing_data_are_checked(world, tmp_path, fake_train_run):
    sft_dir, version = world
    run = fake_train_run("t", sft_dir, version)
    with pytest.raises(ExposureError, match="no step 21"):
        exposure.history(run, 21)
    empty = tmp_path / "runs" / "finetune" / "none"
    empty.mkdir()
    with pytest.raises(ExposureError, match="say which step"):
        exposure.history(empty)
    with pytest.raises(ExposureError, match="neither train_data.json nor train.json"):
        exposure.history(empty, 3)
    # Recorded on another machine: found by run name, else by version among the copies.
    elsewhere = fake_train_run("e", f"/gpu/runs/finetune/{sft_dir.name}", version)
    assert exposure.history(elsewhere).spans[0].sft_dir == sft_dir
    renamed = fake_train_run("r", "/gpu/runs/finetune/other-sft", version)
    assert exposure.history(renamed, copies=[sft_dir]).spans[0].sft_dir == sft_dir
    lost = exposure.history(renamed)
    assert not lost.spans and lost.missing == ["steps 1-10 of r: no local SFT export"]
    wrong = fake_train_run("w", "/gpu/runs/finetune/other-sft", "0000")
    assert exposure.history(wrong, copies=[sft_dir]).missing


def settings(**values):
    return run_config_from_dict(
        {
            "name": "t",
            "kind": "finetune",
            "seed": 3,
            "train": {"sft_run": "one-sft", "grad_accumulation": 4, **values},
        }
    )


def test_resumed_run_with_new_data_continues_the_stream(
    world, tmp_path, fake_train_run, export_sft
):
    sft_dir, version = world
    other, other_version = export_sft("two", 2)
    first = fake_train_run("first", sft_dir, version)
    exposure.write_training_data(first, settings(), sft_dir, version)
    second = tmp_path / "runs" / "finetune" / "second"
    second.mkdir()
    resumed = settings(resume_from=str(first), resume_new_data=True)
    exposure.write_training_data(second, resumed, other, other_version, resume_step=6)
    third = tmp_path / "runs" / "finetune" / "third"
    third.mkdir()
    again = settings(resume_from=str(second))
    exposure.write_training_data(third, again, other, other_version, resume_step=8)
    spans = exposure.history(third, 9).spans
    assert [(s.sft_dir, s.first, s.last, s.shift) for s in spans] == [
        (sft_dir, 1, 6, 0),
        (other, 7, 9, 0),
    ]
    assert [s.sft_dir for s in exposure.history(third, 5).spans] == [sft_dir]
    learned = exposure.exposure(exposure.history(third, 9))
    worlds = {r.id.split(".")[1][:4] for rs in learned.train.values() for r in rs}
    assert worlds == {"w001", "w002"}  # records of both datasets
    recent = [f for f, (first, _) in learned.taught.items() if first >= 7]
    rows = {json.loads(line)["record"] for line in (other / "sft-train.jsonl").open()}
    assert recent and all(
        any(f in r.trace.graph.facts for rs in learned.train.values() for r in rs if r.id in rows)
        for f in recent
    )


def test_warm_start_counts_as_older_steps(world, tmp_path, fake_train_run, export_sft):
    sft_dir, version = world
    other, other_version = export_sft("two", 2)
    source = fake_train_run("source", sft_dir, version)
    warm = tmp_path / "runs" / "finetune" / "warm"
    warm.mkdir()
    exposure.write_training_data(
        warm, settings(), other, other_version, init_adapter=source / train.ADAPTER_DIR
    )
    result = exposure.history(warm, 5)
    assert [(s.sft_dir, s.first, s.last, s.shift) for s in result.spans] == [
        (other, 1, 5, 0),
        (sft_dir, 1, 10, -10),
    ]
    learned = exposure.exposure(result)
    assert min(first for first, _ in learned.taught.values()) <= 0
    # Records of runs from before train_data.json say the same through train.json.
    legacy = fake_train_run(
        "legacy", other, other_version, init_adapter=str(source / train.ADAPTER_DIR)
    )
    assert exposure.history(legacy, 5).spans == result.spans
    # A kept adapter names its own step, two levels below its run.
    early = fake_train_run(
        "early", other, other_version, init_adapter=str(train.kept_adapter(source, 4))
    )
    assert [(s.sft_dir, s.last, s.shift) for s in exposure.history(early, 5).spans] == [
        (other, 5, 0),
        (sft_dir, 4, -4),
    ]
    gone = fake_train_run("gone", other, other_version, init_adapter="/gpu/x-train/adapter")
    assert exposure.history(gone).missing == ["the warm start from x-train: no local run"]


def test_source_quota_replay(world, fake_train_run):
    sft_dir, version = world
    run = fake_train_run("quota", sft_dir, version)
    path = sft_dir / "sft-train.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for i, row in enumerate(rows):
        row["source"] = "guided" if i % 3 == 0 else "worlds"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    quota = {"batch_source": "guided", "source_examples": 2}
    exposure.write_training_data(run, settings(max_steps=10, **quota), sft_dir, version)
    result = exposure.exposure(exposure.history(run))
    examples = train.load_sft(sft_dir)[1]["train"]
    batches = list(islice(train.training_batches(examples, 4, 3, **quota), 10))
    trained = {e.key.rsplit(":", 1)[0] for b in batches for e in b if e.key.endswith(":1")}
    records = [r for rs in result.train.values() for r in rs if r.id in trained]
    assert result.learned == len(trained)
    assert set(result.taught) == {
        f for r in records for f in r.trace.graph.facts if f.id in taught_ids(r)
    }


def test_step_zero_keeps_only_the_warm_start_history(world, fake_train_run):
    sft_dir, version = world
    parent = fake_train_run("parent", sft_dir, version)
    run = fake_train_run(
        "child", sft_dir, version, best_step=0, init_adapter=str(parent / train.ADAPTER_DIR)
    )
    history = exposure.history(run)
    assert history.step == 0
    assert [(s.first, s.last, s.shift) for s in history.spans] == [(1, 10, -10)]
