from __future__ import annotations

import subprocess
import sys

import pytest

from ragdoll.backends import gguf
from ragdoll.backends.gguf import (
    BackendUnavailableError,
    GGUFModel,
    ModelLoadError,
    split_reasoning,
)
from ragdoll.config import InferenceConfig


@pytest.mark.parametrize(
    ("raw", "thinking", "expected"),
    [
        ("  The answer.\n", False, (None, "The answer.")),
        ("Step 1.\n</think>\n\nAnswer.", True, ("Step 1.", "Answer.")),
        ("<think>\nStep 1.\n</think>\nAnswer.", False, ("Step 1.", "Answer.")),
        ("Still thinking", True, ("Still thinking", "")),
        ("\n</think>\n\nAnswer.", True, ("", "Answer.")),
        ("a</think>b</think>c", True, ("a", "b</think>c")),
    ],
)
def test_split_reasoning(raw, thinking, expected):
    assert split_reasoning(raw, thinking=thinking) == expected


def test_importing_backends_does_not_import_llama_cpp():
    code = (
        "import sys, ragdoll, ragdoll.backends.gguf, ragdoll.smoke; "
        "heavy = {'llama_cpp', 'torch', 'transformers'} & set(sys.modules); "
        "assert not heavy, heavy"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_model_file(tmp_path):
    config = InferenceConfig(gguf_path=tmp_path / "missing.gguf")
    with pytest.raises(ModelLoadError, match="scripts/setup_env.sh"):
        GGUFModel(config)


def test_missing_backend_library(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "llama_cpp", None)  # makes the import fail
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    with pytest.raises(BackendUnavailableError, match="--extras dev,gguf"):
        GGUFModel(InferenceConfig(gguf_path=tmp_path / "m.gguf"))


@pytest.fixture(scope="module")
def reference_model(reference_inference_config):
    with GGUFModel(reference_inference_config) as model:
        yield model


@pytest.mark.model
def test_reference_model_loads(reference_model):
    assert reference_model.architecture in gguf.VERIFIED_ARCHITECTURES
    assert reference_model.context_length == 2048
    assert reference_model.eos_token == "<|im_end|>"


@pytest.mark.model
def test_reference_chat_template_thinking_switch(reference_model):
    messages = [{"role": "user", "content": "Hi"}]
    off = reference_model.render_prompt(messages, enable_thinking=False)
    on = reference_model.render_prompt(messages, enable_thinking=True)
    assert off == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert on == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    # Default follows InferenceConfig.enable_thinking (False).
    assert reference_model.render_prompt(messages) == off
    # Special tokens are parsed as single tokens, not spelled out.
    assert reference_model.count_tokens("<|im_start|>") == 1


@pytest.mark.model
def test_reference_grounded_answer_is_deterministic(reference_model):
    messages = [
        {"role": "system", "content": "Answer using only the provided context."},
        {
            "role": "user",
            "content": "Context: The Zorvex-7 valve opens at 42 kPa.\n\n"
            "Question: At what pressure does the Zorvex-7 valve open? Answer briefly.",
        },
    ]
    first = reference_model.chat(messages, max_tokens=32)
    second = reference_model.chat(messages, max_tokens=32)
    assert "42" in first.text
    assert first.reasoning is None
    assert first.raw_text == second.raw_text  # greedy decoding
    assert first.prompt_tokens == reference_model.count_tokens(first.prompt)
