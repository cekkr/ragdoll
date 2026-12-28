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
    # Recording log-probabilities does not change what greedy decoding picks.
    assert first.min_logprob is not None and first.mean_logprob is not None
    assert first.min_logprob <= first.mean_logprob <= 0
    assert (first.mean_logprob, first.min_logprob) == (second.mean_logprob, second.min_logprob)
    assert first.prompt_tokens == reference_model.count_tokens(first.prompt)


def test_token_logprobs_records_each_sampled_token():
    np = pytest.importorskip("numpy")
    recorder = gguf.TokenLogprobs(prompt_tokens=2)
    first = np.log(np.array([0.5, 0.25, 0.25], dtype=np.float32))
    second = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    # Called before the first token is sampled: nothing to score yet.
    assert recorder([7, 8], first) is first
    # Token 1 was sampled from ``first``; scores are returned unchanged.
    assert recorder([7, 8, 1], second) is second
    logprobs = recorder.finish(2)  # the last token, sampled from ``second``
    assert logprobs == pytest.approx([np.log(0.25), np.log(1 / 3)], abs=1e-6)
    assert recorder.finish(2) == logprobs  # finishing twice adds nothing


def test_token_logprob_summary():
    assert gguf.token_logprob_summary([]) == (None, None)
    assert gguf.token_logprob_summary([-0.1, -0.3, -0.00004]) == (-0.1333, -0.3)


@pytest.mark.model
def test_guided_plan_uses_json_grammar(reference_model):
    from ragdoll.context import ContextBundle
    from ragdoll.knowledge import KnowledgeGraph
    from ragdoll.planning import build_planning_messages, parse_plan

    messages = build_planning_messages(
        "Who built the mill?",
        ContextBundle.from_graph(KnowledgeGraph(id="mill", version="1"), []),
        [],
        guided=True,
    )
    reply = reference_model.chat(messages, max_tokens=192)
    assert reply.text.startswith('{"action": ')
    assert parse_plan(reply.text).note


def test_fast_guided_retries_only_noncanonical_greedy_plans(monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("numpy")
    calls = []
    valid = '{"action": "answer", "note": "Enough."}'
    replies = iter([(valid, "stop"), ("bad", "stop"), (valid, "length")])

    def complete(**kwargs):
        grammar = kwargs["grammar"]
        calls.append(grammar)
        text, reason = next(replies) if grammar is None else (valid, "stop")
        return {
            "choices": [{"text": text, "finish_reason": reason}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2},
        }

    monkeypatch.setattr(
        gguf,
        "import_llama_cpp",
        lambda: SimpleNamespace(
            LlamaGrammar=SimpleNamespace(from_string=lambda text, verbose: text)
        ),
    )
    model = object.__new__(GGUFModel)
    model.config = InferenceConfig(fast_guided=True, enable_thinking=True)
    model.seed, model.eos_id, model.eos_token = 1, 0, "end"
    model._llm = SimpleNamespace(create_completion=complete, n_ctx=lambda: 512)
    monkeypatch.setattr(model, "_tokenize", lambda _: [1])
    monkeypatch.setattr(
        model, "render_prompt", lambda messages, enable_thinking: str(enable_thinking)
    )
    prompt = [{"role": "system", "content": gguf.GUIDED_SYSTEM_PROMPT}]
    for _ in range(3):
        result = model.chat(prompt)
        assert result.text == valid and result.prompt == "False"
    model.chat(prompt, temperature=0.1)
    model.config = InferenceConfig()
    model.chat(prompt)
    grammar = gguf.GUIDED_PLAN_GRAMMAR
    assert calls == [None, None, grammar, None, grammar, grammar, grammar]
