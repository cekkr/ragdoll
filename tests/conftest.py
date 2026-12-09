"""Shared pytest configuration.

Tests marked ``@pytest.mark.model`` load real model files (GB-sized, slow) and
are skipped unless pytest runs with ``--run-model``. They never download
anything: a missing model or backend library skips them with the reason.
"""

from __future__ import annotations

import pytest

from ragdoll.config import InferenceConfig


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-model",
        action="store_true",
        default=False,
        help="run tests marked 'model' that load local model files",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-model"):
        return
    skip = pytest.mark.skip(reason="loads a local model; run with --run-model")
    for item in items:
        if item.get_closest_marker("model") is not None:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def reference_inference_config() -> InferenceConfig:
    """Small-context inference config for the reference GGUF; skips if unavailable."""
    pytest.importorskip("llama_cpp")
    config = InferenceConfig(n_ctx=2048, max_tokens=64)
    if not config.resolved_gguf_path().is_file():
        pytest.skip(f"{config.resolved_gguf_path()} missing; run scripts/setup_env.sh")
    return config
