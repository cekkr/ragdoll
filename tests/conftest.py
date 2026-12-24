"""Shared pytest configuration.

Tests marked ``@pytest.mark.model`` load real model files (GB-sized, slow) and
are skipped unless pytest runs with ``--run-model``. They never download
anything: a missing model or backend library skips them with the reason.

Tests marked ``@pytest.mark.cheetah`` start a private cheetah-server (the
``cheetah_server`` fixture) and are skipped unless pytest runs with
``--run-cheetah``; a missing ``cheetah_db`` client or server binary skips them.
"""

from __future__ import annotations

import pytest

from ragdoll.config import InferenceConfig

GATES = {
    "model": ("--run-model", "loads a local model; run with --run-model"),
    "cheetah": ("--run-cheetah", "starts a cheetah-server; run with --run-cheetah"),
}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-model",
        action="store_true",
        default=False,
        help="run tests marked 'model' that load local model files",
    )
    parser.addoption(
        "--run-cheetah",
        action="store_true",
        default=False,
        help="run tests marked 'cheetah' that start a local cheetah-server",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for marker, (option, reason) in GATES.items():
        if config.getoption(option):
            continue
        skip = pytest.mark.skip(reason=reason)
        for item in items:
            if item.get_closest_marker(marker) is not None:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def reference_inference_config() -> InferenceConfig:
    """Small-context inference config for the reference GGUF; skips if unavailable."""
    pytest.importorskip("llama_cpp")
    config = InferenceConfig(n_ctx=2048, max_tokens=64)
    if not config.resolved_gguf_path().is_file():
        pytest.skip(f"{config.resolved_gguf_path()} missing; run scripts/setup_env.sh")
    return config


@pytest.fixture(scope="session")
def cheetah_server():
    """A private cheetah-server for the session; skips if client or binary is missing."""
    pytest.importorskip("cheetah_db")
    from ragdoll.engine.cheetah import LocalCheetahServer
    from ragdoll.paths import cheetah_server_path

    if not cheetah_server_path().is_file():
        pytest.skip(f"{cheetah_server_path()} missing; run scripts/setup_env.sh")
    with LocalCheetahServer() as server:
        yield server


@pytest.fixture
def toy_engine_config():
    """An engine config over the toy KG and documents (memory store, no model)."""
    from ragdoll.config import run_config_from_dict
    from ragdoll.paths import REPO_ROOT

    return run_config_from_dict(
        {
            "name": "toy-engine-test",
            "kind": "engine",
            "engine": {
                "kg_path": str(REPO_ROOT / "examples" / "toy-kg.json"),
                "documents": [str(REPO_ROOT / "examples" / "toy-docs")],
                "document_licence": "Apache-2.0",
            },
        }
    )


@pytest.fixture
def citing_chat():
    """A chat stand-in that answers by citing the first context line of the prompt."""
    import re

    from ragdoll.backends.gguf import Completion

    def chat(messages):
        prompt = messages[-1]["content"]
        found = re.search(r"^\[([^\]]+)\]", prompt, re.MULTILINE)
        text = f"See [{found.group(1)}]." if found else "The context does not contain the answer."
        return Completion(text, None, text, prompt, len(prompt) // 4, 5, "stop", -0.1, -0.5)

    return chat


@pytest.fixture
def export_sft(tmp_path, monkeypatch):
    """``export_sft(name, seed)``: a small worlds dataset under a private runs directory and
    an SFT export of it with one plan and one answer row per trace; ``(directory, version)``."""
    import json

    from ragdoll import paths
    from ragdoll.config import run_config_from_dict
    from ragdoll.dataset import build
    from ragdoll.finetune import sft
    from ragdoll.records import read_records, split_path

    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))

    def export(name, seed, worlds=6):
        config = run_config_from_dict(
            {
                "name": name,
                "kind": "dataset",
                "seed": seed,
                "dataset": {
                    "allowed_licences": ["Apache-2.0"],
                    "worlds": {"count": worlds, "start_index": seed * 100, "questions": 1},
                },
            }
        )
        dataset_dir, ok = build.build(config)
        assert ok
        version = json.loads((dataset_dir / "manifest.json").read_text())["dataset_version"]
        sft_dir = tmp_path / "runs" / "finetune" / f"{name}-sft"
        sft_dir.mkdir(parents=True)
        rows = [
            {"record": r.id, "step": step, "kind": kind, "prompt_ids": [1], "completion_ids": [2]}
            for r in read_records(split_path(dataset_dir, "train"))
            if r.trace is not None
            for step, kind in enumerate(("plan", "answer"))
        ]
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (sft_dir / sft.sft_file("train")).write_text(text)
        report = {
            "version": sft.SFT_VERSION,
            "splits": ["train"],
            "dataset_dir": str(dataset_dir),
            "dataset_version": version,
        }
        (sft_dir / sft.SFT_REPORT).write_text(json.dumps(report))
        return sft_dir, version

    return export


@pytest.fixture
def fake_train_run(tmp_path):
    """``fake_train_run(name, sft_dir, version, **report)``: a finished run's ``train.json``."""
    import json

    from ragdoll.finetune.train import TRAIN_REPORT

    def make(name, sft_dir, version, **report):
        run = tmp_path / "runs" / "finetune" / name
        run.mkdir(parents=True)
        data = {
            "sft_dir": str(sft_dir),
            "dataset_version": version,
            "seed": 3,
            "steps": 20,
            "best_step": 10,
            "settings": {"grad_accumulation": 4},
            **report,
        }
        (run / TRAIN_REPORT).write_text(json.dumps(data))
        return run

    return make
