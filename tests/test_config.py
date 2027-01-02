from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragdoll import paths
from ragdoll.config import (
    CONFIG_SCHEMA_VERSION,
    UNSET,
    ConfigError,
    InferenceConfig,
    RunConfig,
    apply_overrides,
    config_to_dict,
    load_run_config,
    parse_override,
    run_config_from_dict,
)


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "run.toml"
    path.write_text(text)
    return path


def test_minimal_config_uses_defaults(tmp_path):
    config = load_run_config(write(tmp_path, 'name = "a"\nkind = "smoke"\n'))
    assert config == RunConfig(name="a", kind="smoke")
    assert config.seed == 0
    assert config.schema_version == CONFIG_SCHEMA_VERSION
    assert config.inference == InferenceConfig()


def test_full_config(tmp_path):
    config = load_run_config(
        write(
            tmp_path,
            """
name = "gguf-smoke_1.0"
kind = "finetune"
seed = 7
schema_version = 1

[inference]
gguf_path = "models/x.gguf"
n_ctx = 2048
n_gpu_layers = 0
n_threads = 4
max_tokens = 32
temperature = 1
enable_thinking = true
""",
        )
    )
    inf = config.inference
    assert (config.name, config.kind, config.seed) == ("gguf-smoke_1.0", "finetune", 7)
    assert inf.gguf_path == tmp_path.resolve() / "models" / "x.gguf"
    assert (inf.n_ctx, inf.n_gpu_layers, inf.n_threads, inf.max_tokens) == (2048, 0, 4, 32)
    assert inf.temperature == 1.0 and isinstance(inf.temperature, float)
    assert inf.enable_thinking is True


def test_absolute_gguf_path_is_kept(tmp_path):
    target = tmp_path / "abs.gguf"
    config = run_config_from_dict(
        {"name": "a", "kind": "smoke", "inference": {"gguf_path": str(target)}},
        base_dir=Path("/nonexistent"),
    )
    assert config.inference.gguf_path == target.resolve()


def test_default_gguf_path_is_reference_model(monkeypatch):
    monkeypatch.delenv(paths.REFERENCE_GGUF_ENV, raising=False)
    assert InferenceConfig().resolved_gguf_path() == paths.reference_gguf_path()
    assert InferenceConfig(gguf_path=Path("/x.gguf")).resolved_gguf_path() == Path("/x.gguf")


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"kind": "smoke"}, "name: required key is missing"),
        ({"name": "a", "kind": "smoke", "sed": 1}, "unknown key(s): sed"),
        ({"name": "a", "kind": "smoke", "inference": {"ctx": 1}}, "inference: unknown key"),
        ({"name": "a", "kind": "smoke", "inference": 3}, "inference: expected a table"),
        ({"name": "a", "kind": "smoke", "seed": "1"}, "seed: expected int"),
        ({"name": "a", "kind": "smoke", "seed": True}, "seed: expected int"),
        ({"name": "a", "kind": "smoke", "seed": -1}, "seed must be >= 0"),
        ({"name": "a", "kind": "nope"}, "kind 'nope' must be one of"),
        ({"name": "a b", "kind": "smoke"}, "name 'a b' must be"),
        ({"name": "-a", "kind": "smoke"}, "name '-a' must be"),
        ({"name": "a", "kind": "smoke", "schema_version": 2}, "schema_version 2"),
        (
            {"name": "a", "kind": "smoke", "inference": {"enable_thinking": 1}},
            "inference.enable_thinking: expected bool",
        ),
        (
            {"name": "a", "kind": "smoke", "inference": {"temperature": "hot"}},
            "inference.temperature: expected float",
        ),
        (
            {"name": "a", "kind": "smoke", "inference": {"gguf_path": ""}},
            "inference.gguf_path: expected path string",
        ),
        ({"name": "a", "kind": "smoke", "inference": {"n_ctx": 0}}, "n_ctx must be > 0"),
        (
            {"name": "a", "kind": "smoke", "inference": {"n_gpu_layers": -2}},
            "n_gpu_layers must be >= -1",
        ),
        ({"name": "a", "kind": "smoke", "inference": {"n_threads": 0}}, "n_threads must be"),
        ({"name": "a", "kind": "smoke", "inference": {"max_tokens": 0}}, "max_tokens must be"),
        (
            {"name": "a", "kind": "smoke", "inference": {"temperature": -0.1}},
            "temperature must be >= 0",
        ),
    ],
)
def test_invalid_configs(data, message):
    with pytest.raises(ConfigError) as info:
        run_config_from_dict(data)
    assert message in str(info.value)


def test_load_errors_name_the_file(tmp_path):
    bad = write(tmp_path, "name = \n")
    with pytest.raises(ConfigError, match="invalid TOML") as info:
        load_run_config(bad)
    assert str(bad.resolve()) in str(info.value)

    with pytest.raises(ConfigError, match="cannot read"):
        load_run_config(tmp_path / "missing.toml")

    invalid = write(tmp_path, 'name = "a"\nkind = "x"\n')
    with pytest.raises(ConfigError) as info:
        load_run_config(invalid)
    assert str(info.value).startswith(f"{invalid.resolve()}: kind 'x'")


def test_config_to_dict_is_json_and_round_trips(tmp_path):
    config = run_config_from_dict(
        {"name": "a", "kind": "smoke", "inference": {"gguf_path": "m.gguf"}}, base_dir=tmp_path
    )
    data = json.loads(json.dumps(config_to_dict(config)))
    assert data["inference"]["gguf_path"] == str(tmp_path.resolve() / "m.gguf")
    assert data["inference"]["n_threads"] is None
    assert run_config_from_dict(_drop_none(data)) == config


def _drop_none(data):
    if isinstance(data, dict):
        return {k: _drop_none(v) for k, v in data.items() if v is not None}
    return data


def test_dataset_and_eval_sections(tmp_path):
    config = load_run_config(
        write(
            tmp_path,
            """
name = "d"
kind = "dataset"
[dataset]
kg_path = "kg.json"
allowed_licences = ["Apache-2.0", "MIT"]
task_types = ["fact_qa"]
distractors = 0
""",
        )
    )
    assert config.dataset.kg_path == tmp_path.resolve() / "kg.json"
    assert config.dataset.allowed_licences == ("Apache-2.0", "MIT")
    assert config.dataset.task_types == ("fact_qa",)
    assert config.eval is None
    assert (
        run_config_from_dict(_drop_none(json.loads(json.dumps(config_to_dict(config))))) == config
    )

    ev = run_config_from_dict(
        {"name": "e", "kind": "eval", "eval": {"dataset_run": "d", "modes": ["with_context"]}}
    )
    assert ev.eval.modes == ("with_context",) and ev.eval.split == "test"
    assert ev.eval.dataset_dir is None


DATASET = {"kg_path": "kg.json", "allowed_licences": ["MIT"]}


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (
            {"name": "a", "kind": "dataset"},
            'kind "dataset" requires a [dataset] or [curate] section',
        ),
        (
            {"name": "a", "kind": "eval"},
            'kind "eval" requires exactly one of [eval], [judge] and [probe]',
        ),
        (
            {"name": "a", "kind": "dataset", "dataset": {"kg_path": "x"}},
            "allowed_licences: required",
        ),
        (
            {"name": "a", "kind": "dataset", "dataset": {**DATASET, "allowed_licences": []}},
            "allowed_licences must not be empty",
        ),
        (
            {"name": "a", "kind": "dataset", "dataset": {**DATASET, "allowed_licences": "MIT"}},
            "dataset.allowed_licences: expected array",
        ),
        (
            {"name": "a", "kind": "dataset", "dataset": {**DATASET, "allowed_licences": [1]}},
            "dataset.allowed_licences[0]: expected str",
        ),
        (
            {"name": "a", "kind": "dataset", "dataset": {**DATASET, "task_types": ["chat"]}},
            "unknown ['chat']",
        ),
        (
            {
                "name": "a",
                "kind": "dataset",
                "dataset": {**DATASET, "test_fraction": 0.6, "validation_fraction": 0.4},
            },
            "must be < 1",
        ),
        (
            {"name": "a", "kind": "dataset", "dataset": {**DATASET, "near_duplicate_threshold": 0}},
            "near_duplicate_threshold",
        ),
        ({"name": "a", "kind": "eval", "eval": {}}, "exactly one of dataset_dir and dataset_run"),
        (
            {"name": "a", "kind": "eval", "eval": {"dataset_run": "d", "split": "dev"}},
            "eval.split must be one of",
        ),
        (
            {"name": "a", "kind": "eval", "eval": {"dataset_run": "d", "modes": ["x"]}},
            "eval.modes: unknown ['x']",
        ),
        (
            {"name": "a", "kind": "eval", "eval": {"dataset_run": "d", "modes": []}},
            "eval.modes must not be empty",
        ),
        (
            {"name": "a", "kind": "eval", "eval": {"dataset_run": "d", "limit": 0}},
            "eval.limit must be > 0",
        ),
    ],
)
def test_invalid_sections(data, message):
    with pytest.raises(ConfigError) as info:
        run_config_from_dict(data)
    assert message in str(info.value)


PROBE = {"train_run": "t"}


@pytest.mark.parametrize(
    ("probe", "message"),
    [
        ({**PROBE, "train_dir": "x"}, "at most one of train_dir and train_run"),
        ({**PROBE, "slices": []}, "probe.slices must be a non-empty subset"),
        ({**PROBE, "kinds": ["riddle"]}, "probe.kinds must be a non-empty subset"),
        ({**PROBE, "step": 0}, "probe.step"),
        ({**PROBE, "recent_share": 1.0}, "probe.recent_share"),
        ({**PROBE, "graph_nodes": 10}, "probe.graph_nodes"),
        ({**PROBE, "store": "neo4j"}, "probe.store"),
        ({**PROBE, "cheetah_port": 0}, "probe.cheetah_port"),
        ({**PROBE, "wording": "both"}, "needs wordings_dir or wordings_run"),
        ({**PROBE, "wordings_run": "w"}, "plain takes none"),
        ({**PROBE, "repeat_share": 2.0}, "probe.repeat_share"),
    ],
)
def test_invalid_probe_sections(probe, message):
    with pytest.raises(ConfigError) as info:
        run_config_from_dict({"name": "a", "kind": "eval", "probe": probe})
    assert message in str(info.value)


def test_probe_stands_alone_or_next_to_checkpoint_scoring():
    evaluation = {"dataset_run": "d", "split": "validation"}
    for sections in ({"probe": PROBE}, {"probe": {}, "eval": evaluation}):
        assert run_config_from_dict({"name": "a", "kind": "eval", **sections}).probe is not None
    worded = {**PROBE, "wording": "both", "wordings_run": "w"}
    config = run_config_from_dict({"name": "a", "kind": "eval", "probe": worded})
    assert config.probe.wording == "both" and not config.probe.repeats
    with pytest.raises(ConfigError, match="exactly one"):
        run_config_from_dict(
            {"name": "a", "kind": "eval", "probe": PROBE, "judge": {"eval_run": "e"}}
        )
    with pytest.raises(ConfigError, match='needs kind = "eval"'):
        run_config_from_dict({"name": "a", "kind": "smoke", "probe": PROBE})
    with pytest.raises(ConfigError, match="exactly one of"):
        run_config_from_dict(
            {
                "name": "a",
                "kind": "teacher",
                "teacher": {"dataset_run": "d"},
                "wordings": {"dataset_run": "d"},
            }
        )


def test_configs_dir_examples_load():
    for path in sorted((paths.REPO_ROOT / "configs").glob("*.toml")):
        load_run_config(path)


def test_planning_and_serve_sections():
    config = run_config_from_dict(
        {
            "name": "e",
            "kind": "smoke",
            "planning": {"max_rounds": 2, "query_limit": 3},
            "serve": {"host": "::1", "port": 0},
        }
    )
    assert config.planning.max_rounds == 2
    assert config.planning.query_limit == 3
    assert config.serve.port == 0
    assert RunConfig(name="e", kind="smoke").planning.max_rounds == 0
    assert RunConfig(name="e", kind="smoke").serve.host == "127.0.0.1"
    remote = run_config_from_dict(
        {
            "name": "e",
            "kind": "smoke",
            "serve": {"host": "0.0.0.0", "allow_remote": True, "token_env": "RAGDOLL_API_TOKEN"},
        }
    )
    assert remote.serve.allow_remote


@pytest.mark.parametrize(
    ("serve", "message"),
    [
        ({"host": "0.0.0.0"}, "allow_remote"),
        ({"host": "0.0.0.0", "allow_remote": True}, "needs authentication"),
        ({"token_env": "lower-case"}, "environment variable name"),
    ],
)
def test_serve_needs_a_token_beyond_loopback(serve, message):
    with pytest.raises(ConfigError, match=message):
        run_config_from_dict({"name": "e", "kind": "smoke", "serve": serve})


def test_serve_token():
    from ragdoll.config import ServeConfig, serve_token

    assert serve_token(ServeConfig()) is None
    settings = ServeConfig(token_env="RAGDOLL_TEST_TOKEN")
    assert serve_token(settings, {"RAGDOLL_TEST_TOKEN": "x" * 16}) == "x" * 16
    for environ in ({}, {"RAGDOLL_TEST_TOKEN": "short"}):
        with pytest.raises(ConfigError, match="RAGDOLL_TEST_TOKEN"):
            serve_token(settings, environ)


@pytest.mark.parametrize(
    ("section", "message"),
    [
        ({"planning": {"max_rounds": 9}}, "planning.max_rounds"),
        ({"planning": {"query_limit": 0}}, "planning.query_limit"),
        ({"planning": {"max_entities": 0}}, "planning.max_entities"),
        ({"serve": {"port": 70000}}, "serve.port"),
        ({"serve": {"host": "0.0.0.0"}}, "not a loopback address"),
        ({"serve": {"host": "example.org"}}, "not a loopback address"),
        ({"serve": {"max_body_bytes": 10}}, "serve.max_body_bytes"),
    ],
)
def test_invalid_planning_and_serve(section, message):
    with pytest.raises(ConfigError, match=message):
        run_config_from_dict({"name": "e", "kind": "smoke", **section})


def test_dataset_sources_curate_and_render(tmp_path):
    config = run_config_from_dict(
        {
            "name": "mix",
            "kind": "dataset",
            "dataset": {
                "allowed_licences": ["Apache-2.0"],
                "worlds": {"count": 2, "patterns": ["chain"]},
                "imports": [{"format": "musique", "path": "m.jsonl", "counterfactual": True}],
            },
        },
        base_dir=tmp_path,
    )
    assert config.dataset.kg_path is None and config.dataset.worlds.count == 2
    (spec,) = config.dataset.imports
    assert spec.path == tmp_path.resolve() / "m.jsonl" and spec.counterfactual
    curate = run_config_from_dict(
        {
            "name": "c",
            "kind": "dataset",
            "curate": {"base_run": "w", "patches": ["p.jsonl"], "allowed_licences": ["MIT"]},
        }
    )
    assert curate.curate.base_run == "w" and curate.dataset is None
    render = run_config_from_dict({"name": "r", "kind": "finetune", "render": {"dataset_run": "w"}})
    assert render.render.splits == ("train", "validation", "test")


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"dataset": {"allowed_licences": ["MIT"]}}, "set kg_path"),
        (
            {"dataset": {"allowed_licences": ["MIT"], "worlds": {"max_facts": 6}}},
            "max_facts must be <= planning.query_limit",
        ),
        (
            {"dataset": {"allowed_licences": ["MIT"], "worlds": {"patterns": ["x"]}}},
            "worlds.patterns: unknown",
        ),
        (
            {"dataset": {"allowed_licences": ["MIT"], "imports": [{"format": "x", "path": "p"}]}},
            "imports.format",
        ),
        (
            {
                "dataset": {
                    "allowed_licences": ["MIT"],
                    "kg_path": "k",
                    "task_types": ["query_trace"],
                }
            },
            "task_types: unknown",
        ),
        ({"curate": {"patches": ["p"], "allowed_licences": ["MIT"]}}, "base_dir and base_run"),
        (
            {"curate": {"base_run": "w", "allowed_licences": ["MIT"]}},
            "patches, render_run, teacher_run, synth_run",
        ),
        (
            {
                "dataset": {
                    "allowed_licences": ["MIT"],
                    "imports": [{"format": "musique", "path": "p", "splits": ["test", "test"]}],
                }
            },
            "imports.splits",
        ),
        (
            {
                "dataset": {
                    "allowed_licences": ["MIT"],
                    "imports": [
                        {"format": "musique", "path": "p", "records": "l.json", "limit": 3}
                    ],
                }
            },
            "imports.records",
        ),
        (
            {
                "dataset": {"allowed_licences": ["MIT"], "kg_path": "k"},
                "curate": {"base_run": "w", "patches": ["p"], "allowed_licences": ["MIT"]},
            },
            "separate runs",
        ),
    ],
)
def test_dataset_source_errors(data, message):
    with pytest.raises(ConfigError, match=message):
        run_config_from_dict({"name": "a", "kind": "dataset", **data})


def test_planned_eval_mode_needs_planning_rounds():
    data = {"name": "a", "kind": "eval", "eval": {"dataset_run": "d", "modes": ["planned"]}}
    with pytest.raises(ConfigError, match="max_rounds > 0"):
        run_config_from_dict(data)
    config = run_config_from_dict({**data, "planning": {"max_rounds": 4}})
    assert config.eval.modes == ("planned",)


def test_finetune_sections():
    sft = run_config_from_dict(
        {"name": "s", "kind": "finetune", "sft": {"dataset_dir": "d"}}, base_dir=Path("/x")
    )
    assert sft.sft.dataset_dir == Path("/x/d") and sft.sft.splits == ("train", "validation")
    train = run_config_from_dict({"name": "t", "kind": "finetune", "train": {"sft_run": "s"}})
    assert train.train.lora_r == 16 and train.train.device == "auto"
    with pytest.raises(ConfigError, match="only one"):
        run_config_from_dict(
            {
                "name": "t",
                "kind": "finetune",
                "train": {"sft_run": "s"},
                "sft": {"dataset_run": "d"},
            }
        )
    with pytest.raises(ConfigError, match="finetune"):
        run_config_from_dict(
            {
                "name": "t",
                "kind": "eval",
                "eval": {"dataset_run": "d"},
                "export": {"train_run": "t"},
            }
        )
    with pytest.raises(ConfigError, match="test"):
        run_config_from_dict(
            {"name": "s", "kind": "finetune", "sft": {"dataset_run": "d", "splits": ["test"]}}
        )
    with pytest.raises(ConfigError, match="regex"):
        run_config_from_dict(
            {"name": "t", "kind": "finetune", "train": {"sft_run": "s", "lora_targets": "("}}
        )
    with pytest.raises(ConfigError, match="at most one"):
        run_config_from_dict(
            {"name": "e", "kind": "smoke", "inference": {"gguf_path": "a.gguf", "gguf_run": "x"}}
        )


def test_training_checkpoint_scoring_is_opt_in_and_resolves_paths(tmp_path):
    path = tmp_path / "train.toml"
    path.write_text('name = "t"\nkind = "finetune"\n[train]\nsft_run = "s"\n')
    assert load_run_config(path).train.checkpoint_eval is None
    settings = load_run_config(
        path,
        [
            "train.checkpoint_eval.config=score.toml",
            "train.checkpoint_eval.every_hours=2.5",
        ],
    ).train.checkpoint_eval
    assert settings.config == (Path.cwd() / "score.toml").resolve()
    assert settings.every_hours == 2.5
    with pytest.raises(ConfigError, match="requires rolling checkpoints"):
        load_run_config(
            path, ["train.checkpoint_eval.config=score.toml", "train.checkpoint_every=0"]
        )
    with pytest.raises(ConfigError, match="at least one second"):
        load_run_config(
            path, ["train.checkpoint_eval.config=score.toml", "train.checkpoint_eval.every_hours=0"]
        )


def test_gguf_run_resolves_latest_export(tmp_path, monkeypatch):
    monkeypatch.setenv("RAGDOLL_RUNS_DIR", str(tmp_path))
    config = InferenceConfig(gguf_run="exp")
    with pytest.raises(ConfigError, match="no finetune run"):
        config.resolved_gguf_path()
    run = tmp_path / "finetune" / "20260101T000000Z-exp"
    run.mkdir(parents=True)
    assert config.resolved_gguf_path() == run / "model.gguf"


@pytest.mark.parametrize(
    ("text", "keys", "value"),
    [
        ("eval.limit=5", ["eval", "limit"], 5),
        ("inference.temperature = 0.5", ["inference", "temperature"], 0.5),
        ("inference.enable_thinking=true", ["inference", "enable_thinking"], True),
        ('eval.modes=["planned"]', ["eval", "modes"], ["planned"]),
        ('name="quoted"', ["name"], "quoted"),
        ("name=bare-text", ["name"], "bare-text"),  # not TOML: a plain string
        ("eval.dataset_run=", ["eval", "dataset_run"], UNSET),
    ],
)
def test_parse_override(text, keys, value):
    assert parse_override(text) == (keys, value)


@pytest.mark.parametrize("text", ["eval", "=3", "eval..limit=3", "eval.li-mit=3"])
def test_parse_override_rejects_bad_keys(text):
    with pytest.raises(ConfigError, match="expected KEY=VALUE"):
        parse_override(text)


def test_overrides_are_validated_like_the_file(tmp_path):
    path = write(
        tmp_path,
        'name = "e"\nkind = "eval"\n[eval]\ndataset_run = "toy-dataset"\n',
    )
    config = load_run_config(
        path, ["eval.limit=3", "planning.max_rounds=2", "name=e2", "serve.port=0"]
    )
    assert (config.name, config.eval.limit, config.planning.max_rounds) == ("e2", 3, 2)
    assert config.serve.port == 0
    with pytest.raises(ConfigError, match=r"with --set eval\.limt=3.*unknown key\(s\): limt"):
        load_run_config(path, ["eval.limt=3"])
    with pytest.raises(ConfigError, match=r"max_rounds must be in"):
        load_run_config(path, ["planning.max_rounds=99"])
    with pytest.raises(ConfigError, match="expected int"):
        load_run_config(path, ["eval.limit=many"])
    with pytest.raises(ConfigError, match="name is not a table"):
        load_run_config(path, ["name.x=1"])
    # Exclusive keys: remove one with an empty value before setting the other.
    with pytest.raises(ConfigError, match="exactly one of dataset_dir and dataset_run"):
        load_run_config(path, ["eval.dataset_dir=somewhere"])
    swapped = load_run_config(path, ["eval.dataset_run=", "eval.dataset_dir=somewhere"])
    assert swapped.eval.dataset_run is None


def test_override_paths_resolve_against_the_working_directory(tmp_path, monkeypatch):
    sub = tmp_path / "configs"
    sub.mkdir()
    path = sub / "run.toml"
    path.write_text('name = "e"\nkind = "eval"\n[eval]\ndataset_dir = "data"\n')
    assert load_run_config(path).eval.dataset_dir == (sub / "data").resolve()
    monkeypatch.chdir(tmp_path)
    config = load_run_config(path, ["eval.dataset_dir=data"])
    assert config.eval.dataset_dir == (tmp_path / "data").resolve()
    data = apply_overrides({}, ['dataset.allowed_licences=["MIT"]', 'engine.documents=["a"]'])
    assert data["dataset"]["allowed_licences"] == ["MIT"]  # strings, not paths
    assert data["engine"]["documents"] == [str((tmp_path / "a").resolve())]
    assert apply_overrides(data, []) is data


@pytest.mark.parametrize("weight", [0.5, 33, float("nan"), True])
@pytest.mark.parametrize(
    "field", ["first_token_weight", "plan_action_weight", "passage_answer_weight"]
)
def test_invalid_completion_weight(weight, field):
    with pytest.raises(ConfigError, match=field):
        run_config_from_dict(
            {
                "name": "weighted",
                "kind": "finetune",
                "train": {"sft_run": "source", field: weight},
            }
        )


@pytest.mark.parametrize("count", [-1, 10001, True, 2.5])
def test_invalid_history_contrasts(count):
    with pytest.raises(ConfigError, match="history_contrasts"):
        run_config_from_dict(
            {
                "name": "paired",
                "kind": "dataset",
                "dataset": {
                    "allowed_licences": ["Apache-2.0"],
                    "histories": 1,
                    "history_contrasts": count,
                },
            }
        )


def test_pitfall_and_code_settings_are_checked(tmp_path):
    catalogue = paths.REPO_ROOT / "examples" / "pitfalls" / "python-pitfalls.json"
    config = run_config_from_dict(
        {
            "name": "p",
            "kind": "engine",
            "engine": {"pitfalls": [str(catalogue)]},
            "pitfalls": {"check": True, "max_revisions": 3},
        }
    )
    assert config.engine.pitfalls == (catalogue,) and config.pitfalls.max_revisions == 3
    assert run_config_from_dict({"name": "p", "kind": "smoke"}).pitfalls.check is False
    with pytest.raises(ConfigError, match="max_revisions"):
        run_config_from_dict({"name": "p", "kind": "smoke", "pitfalls": {"max_revisions": 4}})
    with pytest.raises(ConfigError, match="kg_run, documents and/or pitfalls"):
        run_config_from_dict({"name": "p", "kind": "engine", "engine": {}})
    evaluation = {"dataset_dir": str(tmp_path), "execute_code": True, "code_timeout": 0}
    with pytest.raises(ConfigError, match="code_timeout"):
        run_config_from_dict({"name": "p", "kind": "eval", "eval": evaluation})


@pytest.mark.parametrize(
    "setting",
    [
        {"cheetah_port": 0},
        {"cheetah_port": 65536},
        {"mixed_batches": "yes"},
        {"init_adapter": "dir", "init_run": "run"},
    ],
)
def test_bad_training_reset_and_mix_settings(setting):
    with pytest.raises(ConfigError):
        run_config_from_dict(
            {"name": "mixed", "kind": "finetune", "train": {"sft_run": "s", **setting}}
        )


def test_guarded_config_requires_compatible_selection_settings():
    from ragdoll.config import ExpandConfig, TrainConfig

    assert ExpandConfig(pool_run="code", pool_version="abc").pool_dir is None
    with pytest.raises(ConfigError, match="pool_dir"):
        ExpandConfig(pool_run="code", pool_dir=Path("."), pool_version="abc")
    with pytest.raises(ConfigError, match="pool_dir"):
        ExpandConfig(pool_version="abc")
    settings = {
        "sft_run": "s",
        "guarded_selection": True,
        "mixed_batches": True,
        "evaluate_before": True,
        "checkpoint_every": 10,
    }
    TrainConfig(**settings)
    for bad in (
        {"mixed_batches": False},
        {"evaluate_before": False},
        {"checkpoint_every": 0},
        {"early_stopping_patience": 1},
        {"validation_examples": 10},
    ):
        with pytest.raises(ConfigError, match="guarded_selection"):
            TrainConfig(**(settings | bad))


def test_eval_code_wrapper_requires_explicit_execution(tmp_path):
    settings = {"dataset_dir": str(tmp_path), "code_python": str(tmp_path / "container")}
    config = {"name": "code", "kind": "eval", "eval": settings}
    with pytest.raises(ConfigError, match="execute_code"):
        run_config_from_dict(config)
    settings["execute_code"] = True
    assert run_config_from_dict(config).eval.code_python == tmp_path / "container"


def test_transcript_interval_is_not_negative():
    from ragdoll.config import TrainConfig

    assert TrainConfig(sft_run="s", transcript_every=0).transcript_every == 0
    with pytest.raises(ConfigError, match="transcript_every"):
        TrainConfig(sft_run="s", transcript_every=-1)


def test_source_quota_and_retrieval_fit_constraints():
    from ragdoll.config import SftConfig, TrainConfig

    with pytest.raises(ConfigError, match="requires retrieved_answers"):
        SftConfig(dataset_run="data", fit_retrieved_answers=True)
    valid = {"sft_run": "s", "batch_source": "synth:guided", "source_examples": 4, "max_steps": 900}
    assert TrainConfig(**valid).source_examples == 4
    for changes in (
        {"batch_source": None},
        {"source_examples": 0},
        {"source_examples": 16},
        {"mixed_batches": True},
        {"max_steps": None},
    ):
        with pytest.raises(ConfigError, match="batch_source"):
            TrainConfig(**(valid | changes))
