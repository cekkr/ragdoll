from __future__ import annotations

import dataclasses
from collections import Counter

import pytest

from ragdoll import paths
from ragdoll.config import ImportConfig, SelectConfig, WorldsConfig
from ragdoll.dataset.importers import import_records
from ragdoll.dataset.select import STRATUM_SHARES, apportion, select_records, stratum
from ragdoll.dataset.worlds import generate_worlds_records

SAMPLE = paths.REPO_ROOT / "tests" / "data" / "musique-sample.jsonl"


def pool():
    worlds = generate_worlds_records(WorldsConfig(count=12), seed=3)
    splits = ["train", "train", "validation", "test"]
    worlds = [dataclasses.replace(r, split=splits[int(r.id[4:9]) % 4]) for r in worlds]
    plain, _ = import_records(ImportConfig(format="musique", path=SAMPLE))
    twins, _ = import_records(ImportConfig(format="musique", path=SAMPLE, counterfactual=True))
    return worlds + plain + twins


def test_strata_and_shares():
    assert abs(sum(STRATUM_SHARES.values()) - 1) < 1e-9
    records = pool()
    kinds = Counter(stratum(r) for r in records)
    assert kinds["musique:2hop"] == 2 and kinds["musique:3hop:cf"] == 1
    assert {k for k in kinds if k.startswith("worlds:")} >= {"worlds:known", "worlds:conflicting"}


def test_apportion_sums_exactly():
    assert apportion(10, {"a": 1, "b": 1, "c": 1}) == {"a": 4, "b": 3, "c": 3}
    assert sum(apportion(7, {"a": 0.2, "b": 0.5, "c": 0.3}).values()) == 7
    assert apportion(5, {"a": 0}) == {"a": 0}


def test_select_is_stable_keeps_splits_and_one_record_per_example():
    records = pool()
    settings = SelectConfig(size=40, seed=5)
    kept, summary = select_records(records, settings)
    again, _ = select_records(list(reversed(records)), settings)
    assert {r.id for r in kept} == {r.id for r in again}
    assert summary["selected"] == len(kept) <= 40
    original = {r.id: r.split for r in records}
    assert all(original[r.id] == r.split for r in kept)
    bases = [r.id.removesuffix(".cf") for r in kept if r.id.startswith("mq.")]
    assert len(bases) == len(set(bases))
    counts = Counter(r.split for r in kept)
    assert counts["train"] > counts["test"] > 0


def test_select_takes_everything_when_small():
    records = pool()
    kept, summary = select_records(records, SelectConfig(size=100000))
    singles = len({r.id.removesuffix(".cf") for r in records})
    assert len(kept) <= singles and summary["from"] == len(records)


def test_kqapro_strata_by_question_kind():
    kqapro = paths.REPO_ROOT / "tests" / "data" / "kqapro-sample" / "train.json"
    records, _ = import_records(ImportConfig(format="kqapro", path=kqapro))
    kinds = Counter(stratum(r) for r in records)
    assert set(kinds) == {
        "kqapro:attribute",
        "kqapro:entity",
        "kqapro:relation",
        "kqapro:compare",
        "kqapro:verify",
        "kqapro:count",
    }
    assert all(k in STRATUM_SHARES for k in kinds)
    # Relation and comparison questions are capped below the other KQA Pro kinds.
    assert STRATUM_SHARES["kqapro:relation"] + STRATUM_SHARES["kqapro:compare"] <= 0.1
    assert sum(v for k, v in STRATUM_SHARES.items() if k.startswith("kqapro:")) == pytest.approx(
        0.2
    )
    every = [dataclasses.replace(r, split="train") for r in records]
    settings = SelectConfig(
        size=len(every), seed=1, train_share=1.0, validation_share=0.0, test_share=0.0
    )
    kept, _ = select_records(every, settings)
    assert len(kept) == len(every)  # every KQA Pro stratum is selectable


def test_synth_and_wordnet_pools_are_stratified():
    base = next(r for r in pool() if r.trace is not None)

    def variants(generator, prefix, params, count):
        return [
            dataclasses.replace(
                base,
                id=f"{prefix}{'.'.join(map(str, params.values()))}.{n}",
                provenance=dataclasses.replace(base.provenance, generator=generator, params=params),
            )
            for n in range(count)
        ]

    synth = [
        r
        for hops, count in ((1, 20), (3, 20), (5, 4))
        for r in variants("ragdoll.dataset.synth", "sy.", {"hops": hops}, count)
    ]
    only = {f"{s}_share": float(s == base.split) for s in ("train", "validation", "test")}
    kept, _ = select_records(synth, SelectConfig(size=12, **only))
    assert Counter(map(stratum, kept)) == {"synth:1hop": 4, "synth:3hop": 4, "synth:5hop": 4}
    words = [
        r
        for language, count in (("eng", 20), ("spa", 5))
        for r in variants(
            "ragdoll.dataset.importers",
            "wn-",
            {"source_language": language, "kind": "synonym"},
            count,
        )
    ]
    kept, _ = select_records(words, SelectConfig(size=8, **only))
    assert Counter(map(stratum, kept)) == {"wordnet:eng:synonym": 4, "wordnet:spa:synonym": 4}
