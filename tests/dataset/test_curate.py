from __future__ import annotations

import dataclasses
import itertools
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ragdoll import paths
from ragdoll.config import run_config_from_dict
from ragdoll.dataset import build, curate
from ragdoll.dataset.curate import PatchError, apply_patches, read_patches
from ragdoll.records import read_records, split_path


@pytest.fixture
def dataset_dir(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    config = run_config_from_dict(
        {
            "name": "w",
            "kind": "dataset",
            "seed": 2,
            "dataset": {"allowed_licences": ["Apache-2.0"], "worlds": {"count": 3, "questions": 1}},
        }
    )
    run_dir, ok = build.build(config)
    assert ok
    return run_dir


def records_of(run_dir):
    return [
        r for s in ("train", "validation", "test") for r in read_records(split_path(run_dir, s))
    ]


def write_patches(path, patches):
    path.write_text("".join(json.dumps(p) + "\n" for p in patches))
    return path


def patch(pid, op, **fields):
    return {"patch": pid, "op": op, "author": "agent:test", "reason": "test", **fields}


def test_apply_edit_variant_drop_add(dataset_dir, tmp_path):
    records = records_of(dataset_dir)
    chain = next(r for r in records if r.trace is not None and r.trace.pattern == "chain")
    known = next(r for r in records if r.trace is not None and r.trace.pattern == "known")
    added = dict(known.to_dict(), id="added.1", question="A new question?")
    path = write_patches(
        tmp_path / "p.jsonl",
        [
            patch("p1", "edit", record=chain.id, set={"question": "Rephrased?"}),
            patch("p2", "variant", record=chain.id, id=f"{chain.id}.v1", set={"question": "Q2?"}),
            patch("p3", "drop", record=known.id),
            patch("p4", "add", record=added),
            patch("p5", "edit", record="no-such-record", set={"question": "x"}),
            patch("p1", "drop", record=chain.id),
            patch("p6", "edit", record=chain.id, set={"group": "elsewhere"}),
            patch("p7", "edit", record=chain.id, set={"rounds": [{"reply": {"action": "x"}}]}),
        ],
    )
    out, statuses = apply_patches(records, read_patches(path))
    status = {s["patch"] + str(i): s["status"] for i, s in enumerate(statuses)}
    assert list(status.values()) == ["applied"] * 4 + ["rejected"] * 4
    by_id = {r.id: r for r in out}
    assert by_id[chain.id].question == "Rephrased?"
    assert by_id[chain.id].provenance.lineage[-1]["patch"] == "p1"
    variant = by_id[f"{chain.id}.v1"]
    assert variant.group == chain.group and variant.split == chain.split
    assert variant.provenance.lineage[-1]["parent"] == chain.id
    assert known.id not in by_id
    assert by_id["added.1"].split == known.split  # inherits its group's split


def test_read_patches_rejects_malformed(tmp_path):
    path = write_patches(tmp_path / "p.jsonl", [{"patch": "p1", "op": "edit"}])
    with pytest.raises(PatchError, match="author"):
        read_patches(path)
    path = write_patches(tmp_path / "p.jsonl", [patch("p1", "rewrite")])
    with pytest.raises(PatchError, match="op must be"):
        read_patches(path)


def test_curate_cli_writes_a_child_dataset(dataset_dir, tmp_path, capsys):
    record = next(r for r in records_of(dataset_dir) if r.trace is not None)
    path = write_patches(
        tmp_path / "p.jsonl",
        [patch("p1", "variant", record=record.id, id=f"{record.id}.v1", set={"question": "Q?"})],
    )
    config = tmp_path / "curate.toml"
    config.write_text(
        'name = "w-curated"\nkind = "dataset"\n[curate]\n'
        f'base_dir = "{dataset_dir}"\npatches = ["{path}"]\nallowed_licences = ["Apache-2.0"]\n'
    )
    assert curate.main([str(config)]) == 0
    (child,) = (tmp_path / "runs").glob("dataset/*-w-curated")
    manifest = json.loads((child / "manifest.json").read_text())
    parent = json.loads((dataset_dir / "manifest.json").read_text())
    assert manifest["parent"]["dataset_version"] == parent["dataset_version"]
    assert manifest["sources"][-1]["applied"] == 1 and manifest["validation"]["ok"]
    assert len(records_of(child)) == len(records_of(dataset_dir)) + 1

    bad = write_patches(tmp_path / "bad.jsonl", [patch("p9", "drop", record="nope")])
    text = config.read_text().replace(str(path), str(bad)).replace("w-curated", "w-curated-2")
    config.write_text(text)  # another name: two runs in one second must not collide
    assert curate.main([str(config)]) == 1
    assert "rejected p9" in capsys.readouterr().out


def test_example_patches_apply_to_the_example_worlds_dataset(monkeypatch, tmp_path):
    from ragdoll.config import load_run_config

    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    configs = paths.REPO_ROOT / "configs"
    _, ok = build.build(load_run_config(configs / "worlds-dataset.toml"))
    assert ok
    run_dir, ok = curate.curate(load_run_config(configs / "worlds-curate.toml"))
    statuses = json.loads((run_dir / "patches.json").read_text())["patches"]
    assert ok and [s["status"] for s in statuses] == ["applied"] * 3


def test_curated_worlds_keep_the_test_split_and_add_citation_distractors(dataset_dir):
    worlds = {"start_index": 100, "count": 6, "questions": 2, "matched_distractors": True}
    config = run_config_from_dict(
        {
            "name": "enriched",
            "kind": "dataset",
            "seed": 2,
            "curate": {
                "base_dir": str(dataset_dir),
                "allowed_licences": ["Apache-2.0"],
                "worlds": worlds,
                "worlds_validation_fraction": 0.4,
            },
        }
    )
    out, ok = curate.curate(config)
    assert ok
    assert split_path(out, "test").read_bytes() == split_path(dataset_dir, "test").read_bytes()
    base = {r.id for r in records_of(dataset_dir)}
    added = [r for r in records_of(out) if r.id not in base]
    assert {r.split for r in added} == {"train", "validation"}
    assert all(r.provenance.lineage[-1]["op"] == "add" for r in added)
    assert any(
        r.trace is not None
        and any(
            a.predicate == b.predicate and a.subject != b.subject
            for a in r.context.graph.facts
            if a.id not in r.citations
            for b in r.trace.graph.facts
            if b.id in r.citations
        )
        for r in added
    )


def test_curate_expansion_preserves_base_and_verifies_pool(dataset_dir):
    settings = {"base_dir": str(dataset_dir), "allowed_licences": ["Apache-2.0"]}
    pool, ok = curate.curate(
        run_config_from_dict(
            {
                "name": "pool",
                "kind": "dataset",
                "seed": 2,
                "curate": {
                    **settings,
                    "worlds": {"start_index": 100, "count": 30},
                    "worlds_validation_fraction": 0.4,
                },
            }
        )
    )
    assert ok
    version = json.loads((pool / "manifest.json").read_text())["dataset_version"]
    config = run_config_from_dict(
        {
            "name": "expanded",
            "kind": "dataset",
            "seed": 2,
            "curate": {**settings, "expand": {"pool_dir": str(pool), "pool_version": version}},
        }
    )
    split_path(pool, "test").unlink()
    out, ok = curate.curate(config)
    assert ok
    assert split_path(out, "test").read_bytes() == split_path(dataset_dir, "test").read_bytes()
    for split in ("train", "validation"):
        base = read_records(split_path(dataset_dir, split))
        expanded = read_records(split_path(out, split))
        assert len(expanded) == 3 * len(base)
        assert expanded[: len(base)] == base
        assert all(
            r.provenance.lineage[-1]["file"] == "[curate.expand]" for r in expanded[len(base) :]
        )

    targeted = run_config_from_dict(
        {
            "name": "targeted",
            "kind": "dataset",
            "seed": 2,
            "curate": {
                **settings,
                "expand": {
                    "pool_run": "pool",
                    "pool_version": version,
                    "train_records": 3,
                    "patterns": ["inverse"],
                    "strata": ["worlds:"],
                },
            },
        }
    )
    out, ok = curate.curate(targeted)
    assert ok
    assert read_records(split_path(out, "validation")) == read_records(
        split_path(dataset_dir, "validation")
    )
    base = read_records(split_path(dataset_dir, "train"))
    added = read_records(split_path(out, "train"))[len(base) :]
    assert len(added) == 3
    assert {r.trace.pattern for r in added} == {"inverse"}
    sources = json.loads((out / "manifest.json").read_text())["sources"]
    summary = next(s["expand"] for s in sources if "expand" in s)
    assert summary["split_counts"] == {"train": 3, "validation": 0}
    assert summary["patterns"] == ["inverse"]

    part = {"pool_run": "pool", "pool_version": version, "strata": ["worlds:"]}
    parts = [
        {**part, "train_records": 3, "patterns": ["inverse"]},
        {**part, "train_records": 2, "validation_records": 1, "patterns": ["inverse", "missing"]},
    ]
    out, ok = curate.curate(
        run_config_from_dict(
            {
                "name": "parts",
                "kind": "dataset",
                "seed": 2,
                "curate": {**settings, "parts": parts},
            }
        )
    )
    assert ok
    grown = read_records(split_path(out, "train"))
    assert grown[: len(base)] == base
    # the second part never repeats a record of the first
    assert len({r.id for r in grown}) == len(grown) == len(base) + 5
    assert [r.id for r in grown[len(base) :][:3]] == [r.id for r in added]
    assert len(read_records(split_path(out, "validation"))) == 1 + len(
        read_records(split_path(dataset_dir, "validation"))
    )
    sources = json.loads((out / "manifest.json").read_text())["sources"]
    summaries = next(s["parts"] for s in sources if "parts" in s)
    assert [s["split_counts"]["train"] for s in summaries] == [3, 2]

    with split_path(pool, "validation").open("a") as stream:
        stream.write("\n")
    with pytest.raises(PatchError, match="SHA-256 mismatch"):
        curate.curate(config)


@pytest.mark.parametrize(
    ("expand", "message"),
    [
        ({"train_records": 0}, "adds no records"),
        ({"validation_records": -1}, "must be >= 0"),
        ({"patterns": ["sideways"]}, "unknown"),
        ({"strata": [""]}, "empty strings"),
    ],
)
def test_expand_config_checks(expand, message):
    from ragdoll.config import ConfigError, ExpandConfig

    with pytest.raises(ConfigError, match=message):
        ExpandConfig(pool_dir=Path("pool"), pool_version="v", **expand)


def test_parts_exclude_expand_and_edits():
    from ragdoll.config import ConfigError, CurateConfig, ExpandConfig, SelectConfig

    part = ExpandConfig(pool_dir=Path("pool"), pool_version="v", train_records=1)
    base = {"allowed_licences": ("Apache-2.0",), "base_run": "base", "parts": (part,)}
    CurateConfig(**base)
    with pytest.raises(ConfigError, match="at most one of expand and parts"):
        CurateConfig(**base, expand=part)
    with pytest.raises(ConfigError, match="on their own"):
        CurateConfig(**base, select=SelectConfig(size=1))


def test_synth_run_patches_are_added(dataset_dir, monkeypatch):
    from ragdoll.backends.gguf import Completion
    from ragdoll.dataset import synth

    def chat(messages, temperature=0.0):
        return Completion("{}", None, "{}", "", 1, 1, "stop")

    assert (
        curate.synth_patch_files(
            run_config_from_dict(
                {
                    "name": "c",
                    "kind": "dataset",
                    "curate": {
                        "base_dir": str(dataset_dir),
                        "allowed_licences": ["Apache-2.0"],
                        "patches": ["x"],
                    },
                }
            ).curate
        )
        == []
    )
    synth_dir, _ = synth.run(
        run_config_from_dict(
            {"name": "s", "kind": "teacher", "synth": {"sources": ["worlds"], "worlds_count": 1}}
        ),
        chat=chat,
    )
    config = run_config_from_dict(
        {
            "name": "c",
            "kind": "dataset",
            "curate": {
                "base_dir": str(dataset_dir),
                "allowed_licences": ["Apache-2.0"],
                "synth_run": "s",
            },
        }
    )
    assert curate.synth_patch_files(config.curate) == [synth_dir / synth.PATCHES_FILE]
    run_dir, ok = curate.curate(config)
    assert ok and len(records_of(run_dir)) == len(records_of(dataset_dir))  # nothing passed
    manifest = json.loads((run_dir / "manifest.json").read_text())
    (use,) = [s for s in manifest["sources"] if s["kind"] == "synth"]
    assert use["used_by"] == ["c"] and use["max_uses"] == curate.SYNTH_MAX_USES

    def named(name):
        return dataclasses.replace(config, name=name)

    seconds = itertools.count(1)  # several runs of one name within a second
    real_create = curate.create_run_dir
    monkeypatch.setattr(
        curate,
        "create_run_dir",
        lambda cfg: real_create(
            cfg, now=datetime(2030, 1, 1, tzinfo=UTC) + timedelta(seconds=next(seconds))
        ),
    )

    curate.curate(config)  # the same dataset again is not a new use
    curate.curate(named("d"))
    assert sorted(curate.synth_uses(synth_dir / synth.PATCHES_FILE)) == ["c", "d"]
    with pytest.raises(PatchError, match="already applied by datasets"):
        curate.curate(named("e"))
    curate.curate(named("d"))  # an earlier user may still rebuild
    with pytest.raises(PatchError, match="no synth run"):
        curate.synth_patch_files(
            run_config_from_dict(
                {
                    "name": "c",
                    "kind": "dataset",
                    "curate": {
                        "base_dir": str(dataset_dir),
                        "allowed_licences": ["Apache-2.0"],
                        "synth_run": "missing",
                    },
                }
            ).curate
        )


def test_edit_preserves_guided_format(dataset_dir, tmp_path):
    record = next(r for r in records_of(dataset_dir) if r.trace and r.trace.pattern == "known")
    record = dataclasses.replace(record, trace=dataclasses.replace(record.trace, planning_format=2))
    rounds = [{"reply": {"action": "answer", "note": "The evidence is present."}}]
    path = write_patches(
        tmp_path / "edit.jsonl", [patch("edit", "edit", record=record.id, set={"rounds": rounds})]
    )
    (edited,), (status,) = apply_patches([record], read_patches(path))
    assert status["status"] == "applied"
    assert edited.trace.planning_format == 2 and edited.trace.rounds[0].reply == rounds[0]["reply"]


def test_passage_pairs_keep_the_same_visible_clues_and_replay(monkeypatch, tmp_path):
    from ragdoll.config import ConfigError, CurateConfig, PlanningConfig, RetrievalConfig
    from ragdoll.finetune.traces import replay_record

    monkeypatch.setenv("RAGDOLL_RUNS_DIR", str(tmp_path))
    base = paths.REPO_ROOT / "datasets/agentic-1k-v3"
    settings = {
        "base_dir": base,
        "allowed_licences": ("Apache-2.0", "CC-BY-SA-4.0"),
        "passage_readiness": True,
    }
    with pytest.raises(ConfigError, match="own"):
        CurateConfig(**settings, guided_readiness=True)
    cfg = run_config_from_dict(
        {
            "name": "passages",
            "kind": "dataset",
            "curate": {
                **settings,
                "base_dir": str(base),
                "allowed_licences": list(settings["allowed_licences"]),
            },
        }
    )
    child, ok = curate.curate(cfg)
    assert ok
    for split in ("validation", "test"):
        assert split_path(child, split).read_bytes() == split_path(base, split).read_bytes()
    originals = {r.id: r for r in read_records(split_path(base, "train"))}
    rows = {r.id: r for r in read_records(split_path(child, "train"))}
    added = rows.keys() - originals.keys()
    assert added
    for key in added:
        row = rows[key]
        parent = originals[row.provenance.params["parent"]]
        assert row.group == parent.group and row.provenance.lineage[-1]["op"] == "add"
        assert row.answer == parent.answer and row.trace.graph == parent.trace.graph
        assert not list(curate.passage_variants(row, 1))
        replay = replay_record(row, RetrievalConfig(token_budget=4096), PlanningConfig())
        assert replay.ok, replay.problems
        if key.endswith(".passage_ready"):
            assert row.trace.rounds[0].action == "answer"
            continue
        ready = rows[parent.id + ".passage_ready"]
        a, b = row.context.items, ready.context.items
        assert len(a) == len(b) and sum(x != y for x, y in zip(a, b, strict=True)) == 1
        assert set(b) == set(parent.citations)
        assert set(b) - set(a) == {parent.citations[-1]}
        assert row.trace.rounds == parent.trace.rounds[-2:]
        assert parent.citations[-1] in replay.rounds[0]["new_items"]
        assert not list(curate.passage_variants(dataclasses.replace(parent, split="test"), 1))
        assert not list(
            curate.passage_variants(dataclasses.replace(parent, question=parent.answer), 1)
        )


def test_passage_distractors_are_shared_and_replay():
    from ragdoll.config import ConfigError, CurateConfig, PlanningConfig, RetrievalConfig
    from ragdoll.finetune.traces import replay_record

    base = paths.REPO_ROOT / "datasets/agentic-1k-v3"
    with pytest.raises(ConfigError, match="passage_distractors"):
        CurateConfig(base_dir=base, allowed_licences=("Apache-2.0",), passage_distractors=1)
    pairs = bridges = 0
    for parent in read_records(split_path(base, "train")):
        variants = list(curate.passage_variants(parent, 47, 2, bridge=True))
        if not variants:
            continue
        pairs += 1
        query, ready, *extra = variants
        if extra:
            bridges += 1
            (link,) = extra
            assert link.trace.rounds == (parent.trace.rounds[0], parent.trace.rounds[-1])
            assert set(ready.context.items) - set(link.context.items) == {parent.citations[0]}
            assert parent.citations[-1] in link.context.items
        assert variants == list(curate.passage_variants(parent, 47, 2, bridge=True))
        assert len(ready.context.items) == len(parent.citations) + 2
        assert set(ready.context.items) - set(query.context.items) == {parent.citations[-1]}
        assert (
            sum(a != b for a, b in zip(query.context.items, ready.context.items, strict=True)) == 1
        )
        for row in variants:
            assert row.provenance.params["passage_distractors"] == 2
            replay = replay_record(row, RetrievalConfig(token_budget=4096), PlanningConfig())
            assert replay.ok, replay.problems
    assert pairs and bridges


def _chain(number, links, answer, *, ending=None, question=None, split="train", shared=None):
    """A fictional MuSiQue example whose answer takes ``links`` passages."""
    from ragdoll.dataset.importers import _musique_record

    names = [f"Place{chr(97 + k)}{number}x" for k in range(links)]
    texts = [f"{names[k]} sits above {names[k + 1]}." for k in range(links - 1)]
    texts.append(shared or f"{names[-1]} has the mayor {answer}.")
    hops = [f"below {names[0]}"]
    hops += [f"below #{k}" for k in range(1, links - 1)]
    hops.append(f"mayor of #{links - 1}")
    ids = [number * 10 + k for k in range(links - 1)] + [ending or number * 10 + 9]
    extra = [f"Harbour {k} has a mayor and a pier." for k in range(6)]
    data = {
        "id": f"{links}hop__" + "_".join(map(str, ids)),
        "question": question or f"Who is mayor of the town {links - 1} steps below {names[0]}?",
        "answer": answer,
        "answer_aliases": [],
        "paragraphs": [
            {"idx": k, "title": f"Note {number} {k}", "paragraph_text": text}
            for k, text in enumerate([*texts, *extra])
        ],
        "question_decomposition": [
            {
                "id": ids[k],
                "question": hops[k],
                "answer": (names[1:] + [answer])[k],
                "paragraph_support_idx": k,
            }
            for k in range(links)
        ],
    }
    record, status = _musique_record(data, "CC-BY-SA-4.0", False, f"g{number}")
    assert status == "converted", status
    return dataclasses.replace(record, split=split)


def test_reasoning_questions_are_unseen_sound_and_replay(monkeypatch, tmp_path):
    from ragdoll.config import (
        ConfigError,
        CurateConfig,
        PlanningConfig,
        ReasoningConfig,
        RetrievalConfig,
    )
    from ragdoll.dataset.manifest import build_manifest
    from ragdoll.finetune.sft import step_source
    from ragdoll.finetune.traces import replay_record

    both = "Placeb7x had the mayor Orla Venn and Placeb8x has the mayor Tam Ruell."
    held = "Placeb9x has the mayor Ines Dorn."
    pool_rows = [
        _chain(1, 3, "Mara Vale"),
        _chain(2, 2, "Osric Lend"),  # short, and no other question ends in its passage
        _chain(3, 3, "about forty people"),  # not a name or number
        _chain(4, 3, "Ivo Brandt", question="Who rules the neighbor of Placea4x?"),
        _chain(5, 3, "Pia Holt"),  # its question is in the base
        _chain(6, 3, "Nils Aker"),  # its group is held out
        _chain(7, 2, "Orla Venn", shared=both),
        _chain(8, 2, "Tam Ruell", shared=both),
        _chain(9, 2, "Ines Dorn", shared=held),  # its passage is held out
        *(_chain(k, 3, "Lena Moss", ending=777) for k in range(20, 24)),
    ]
    base_rows = [
        pool_rows[4],
        dataclasses.replace(_chain(30, 2, "Rolf Winter", split="validation"), group="g6"),
        _chain(31, 2, "Ines Dorn", shared=held, split="validation"),
    ]
    from ragdoll.records import write_records

    pool = tmp_path / "pool"
    pool.mkdir()
    for split in ("train", "validation", "test"):
        write_records(split_path(pool, split), pool_rows if split == "train" else [])
    manifest = build_manifest(
        pool,
        name="pool",
        records=pool_rows,
        kg=None,
        kg_path=None,
        generator="test",
        generator_version="1",
        seed=1,
        validation={"ok": True, "errors": 0, "warnings": 0, "issues_by_code": {}},
        sources=[],
    )
    (pool / "manifest.json").write_text(json.dumps(manifest))
    settings = ReasoningConfig(
        pool_dir=pool, pool_version=manifest["dataset_version"], per_answer=2, distractors=2
    )
    patches, summary = curate.reasoning_patches(base_rows, settings, 47)
    assert summary["questions"] == {"contrast": 2, "chain": 3}
    assert summary["outcomes"]["held_out"] == 2 and summary["outcomes"]["unsound"] == 2
    assert patches == curate.reasoning_patches(base_rows, settings, 47)[0]

    merged, statuses = apply_patches(base_rows, patches)
    assert {s["status"] for s in statuses} == {"applied"}
    added = {r.id: r for r in merged if "mistake" in r.provenance.params}
    assert added and {step_source(r) for r in added.values()} == {"musique:reasoning"}
    parents = {r.id for r in added.values() if "parent" not in r.provenance.params}
    endings = [key.rsplit("_", 1)[-1] for key in parents]
    assert endings.count("777") == 2 and len(added) == 3 * len(parents)
    kinds = {added[key].answer_keys[0]: added[key].provenance.params["mistake"] for key in parents}
    assert kinds == {
        "Mara Vale": "chain",
        "Lena Moss": "chain",
        "Orla Venn": "contrast",
        "Tam Ruell": "contrast",
    }
    for row in added.values():
        assert row.split == "train"
        replay = replay_record(row, RetrievalConfig(token_budget=4096), PlanningConfig())
        assert replay.ok, (row.id, replay.problems)
    # The two contrast questions read the same passage and give different answers.
    ready = [
        added[k + ".passage_ready"] for k in parents if kinds[added[k].answer_keys[0]] != "chain"
    ]
    assert len({r.trace.graph.node(r.citations[-1]).text for r in ready}) == 1

    with pytest.raises(curate.PatchError, match="version"):
        curate.reasoning_patches(base_rows, dataclasses.replace(settings, pool_version="other"), 47)
    with pytest.raises(ConfigError, match="own"):
        CurateConfig(
            base_dir=pool,
            allowed_licences=("CC-BY-SA-4.0",),
            reasoning=settings,
            passage_readiness=True,
        )
    with pytest.raises(ConfigError, match="both 0"):
        ReasoningConfig(pool_dir=pool, pool_version="v", chains=0, contrasts=0)
