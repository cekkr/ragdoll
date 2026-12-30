from __future__ import annotations

import hashlib
import json
from collections import Counter

import pytest

from ragdoll import paths
from ragdoll.backends.gguf import Completion
from ragdoll.config import ConfigError, WorldsConfig, run_config_from_dict
from ragdoll.dataset import build
from ragdoll.dataset.worlds import generate_worlds_records
from ragdoll.finetune import compare, evaluate
from ragdoll.finetune.metrics import intervals, wilson
from ragdoll.finetune.validation import fixed_panel, stratum, validation_draw, validation_pool
from ragdoll.records import split_path


@pytest.fixture(scope="module")
def records():
    return generate_worlds_records(WorldsConfig(count=30), seed=11)


def ids(rows):
    return {r.id for r in rows}


def test_pool_is_fixed_traces_only_and_proportional(records):
    pool = validation_pool(records, 500, seed=11)
    assert len(ids(pool)) == 500
    assert all(r.trace is not None for r in pool)
    assert ids(pool) == ids(validation_pool(records[::-1], 500, seed=11))
    assert ids(pool) != ids(validation_pool(records, 500, seed=12))
    traces = [r for r in records if r.trace is not None]
    share = Counter(map(stratum, traces))
    for name, count in Counter(map(stratum, pool)).items():
        assert abs(count - 500 * share[name] / len(traces)) <= 1


def test_consecutive_draws_are_random_and_cover_the_pool(records):
    pool = validation_pool(records, 500, seed=11)
    draws = [validation_draw(pool, 50, "11", i) for i in range(20)]
    assert all(len(ids(d)) == 50 for d in draws)
    assert set.union(*map(ids, draws[:10])) == ids(pool)
    assert set.union(*map(ids, draws[10:])) == ids(pool)
    assert ids(draws[0]) != ids(draws[10])  # a new cycle is a new shuffle
    assert ids(draws[3]) == ids(validation_draw(pool, 50, "11", 3))
    assert ids(draws[0]) != ids(validation_draw(pool, 50, "other run", 0))
    mix = Counter(map(stratum, pool))
    for name, count in Counter(map(stratum, draws[0])).items():
        assert abs(count - mix[name] / 10) <= 1


def test_pool_larger_than_the_split_is_refused(records):
    with pytest.raises(ConfigError, match="only"):
        validation_pool(records[:100], 500, seed=1)


@pytest.mark.parametrize(
    ("section", "message"),
    [
        ({"pool": 500, "limit": 49}, "limit >= 50"),
        ({"pool": 500}, "limit >= 50"),
        ({"pool": 500, "limit": 60}, "multiple"),
        ({"pool": 500, "limit": 50, "split": "test"}, "validation"),
        ({"draw": 1}, "needs eval.pool"),
        ({"pool": 500, "limit": 50, "draw": -1}, "draw must be"),
        ({"validation_panel": "panel.json", "split": "test"}, "validation_panel requires"),
        ({"validation_panel": "panel.json", "limit": 50}, "validation_panel requires"),
        ({"legacy_max_rounds": 5}, "legacy_max_rounds needs"),
    ],
)
def test_invalid_pool_settings(section, message):
    with pytest.raises(ConfigError, match=message):
        config(**section)


def config(**section):
    return run_config_from_dict(
        {
            "name": "t-draw",
            "kind": "eval",
            "eval": {
                "dataset_run": "worlds",
                "split": "validation",
                "modes": ["with_context"],
                **section,
            },
        }
    )


def test_wilson_interval():
    assert wilson(0.8, 50) == pytest.approx((0.6696, 0.8876), abs=1e-3)
    assert wilson(1.0, 50)[1] == 1.0
    assert wilson(1.0, 50)[0] < 0.94
    cell = {"answer_correct": None, "refusal_correct": 0.5, "n_refusal_correct": 10}
    assert set(intervals({"planned": {"all": cell}})["planned"]) == {"refusal_correct"}


def test_fixed_panel_checks_snapshot_membership_and_order(records, tmp_path):
    from dataclasses import replace

    chosen = [replace(r, split="validation") for r in records[:2]]
    dataset_file = split_path(tmp_path, "validation")
    dataset_file.write_bytes(b"fixture bytes")
    path = tmp_path / "panel.json"
    payload = {
        "version": 1,
        "dataset_version": "fixture",
        "validation_sha256": hashlib.sha256(dataset_file.read_bytes()).hexdigest(),
        "questions": [{"id": r.id, "question": r.question} for r in reversed(chosen)],
    }

    def select():
        path.write_text(json.dumps(payload))
        return fixed_panel(path, tmp_path, {"dataset_version": "fixture"}, chosen)

    actual, sample = select()
    assert actual == chosen[::-1]
    assert sample["size"] == 2 and sample["validation_sha256"] == payload["validation_sha256"]
    dataset_file.write_bytes(b"other bytes")
    with pytest.raises(ConfigError, match="checksum"):
        select()
    dataset_file.write_bytes(b"fixture bytes")
    payload["questions"][0]["question"] = "Changed?"
    with pytest.raises(ConfigError, match="changed question"):
        select()
    payload["questions"][0] = payload["questions"][1]
    with pytest.raises(ConfigError, match="duplicate"):
        select()


def test_readiness_panel_has_one_hundred_distinct_questions():
    path = paths.REPO_ROOT / "examples/validation/readiness-100.json"
    panel = json.loads(path.read_text(encoding="utf-8"))
    assert len({q["id"] for q in panel["questions"]}) == len(panel["questions"]) == 100
    assert len({q["question"].casefold().strip() for q in panel["questions"]}) == 100
    assert len({q["group"] for q in panel["questions"]}) == 100
    assert set(
        Counter((q["source"], q["planning_format"]) for q in panel["questions"][-30:]).values()
    ) == {5}


def test_evaluate_scores_a_recorded_random_draw(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    dataset = {
        "allowed_licences": ["Apache-2.0"],
        "validation_fraction": 0.5,
        "worlds": {"count": 12},
    }
    built = run_config_from_dict(
        {"name": "worlds", "kind": "dataset", "seed": 11, "dataset": dataset}
    )
    assert build.build(built)[1]

    def chat(messages):
        return Completion("no", None, "no", messages[1]["content"], 1, 1, "stop")

    runs = []
    for name, draw in (("a", 3), ("b", 3), ("c", 4), ("d", None)):
        settings = {"pool": 100, "limit": 50} | ({} if draw is None else {"draw": draw})
        run_config = config(**settings)
        object.__setattr__(run_config, "name", name)
        run_dir = evaluate.run(run_config, chat=chat)
        lines = (run_dir / evaluate.PREDICTIONS_FILE).read_text().splitlines()
        metrics = json.loads((run_dir / evaluate.METRICS_FILE).read_text())
        assert len(lines) == metrics["dataset"]["records"] == 50
        assert "refusal_correct" in metrics["intervals"]["with_context"]
        runs.append(metrics)
    first, again, other, random_draw = runs
    assert first["dataset"]["sample"] == again["dataset"]["sample"]
    assert random_draw["dataset"]["sample"]["draw"] >= 0
    assert compare.compare(first, again)
    with pytest.raises(compare.CompareError, match="different validation records"):
        compare.compare(first, other)
