from __future__ import annotations

import pytest

from ragdoll.config import InferenceConfig
from ragdoll.finetune import export


def test_missing_llama_cpp_tools(tmp_path):
    with pytest.raises(export.ExportError, match="--with-llama-cpp"):
        export.llama_tools(tmp_path)
    (tmp_path / "convert_hf_to_gguf.py").write_text("")
    (tmp_path / "build" / "bin").mkdir(parents=True)
    (tmp_path / "build" / "bin" / "llama-quantize").write_text("")
    convert, quantize = export.llama_tools(tmp_path)
    assert convert.name == "convert_hf_to_gguf.py" and quantize.name == "llama-quantize"


@pytest.mark.model
def test_verify_gguf_against_sft_tokenizer(reference_inference_config: InferenceConfig):
    from ragdoll.backends.gguf import GGUFModel

    gguf = reference_inference_config.resolved_gguf_path()
    with GGUFModel(InferenceConfig(gguf_path=gguf), vocab_only=True) as model:
        prompt = model.render_prompt([{"role": "user", "content": "Hi"}], enable_thinking=False)
        completion = '{"action": "answer"}' + model.eos_token
        sft = {
            "tokenizer": {"architecture": model.architecture, "eos_id": model.eos_id},
            "parity_samples": [
                {
                    "prompt": prompt,
                    "completion": completion,
                    "prompt_ids": model.tokenize(prompt),
                    "completion_ids": model.tokenize(completion),
                }
            ],
        }
        template = model.chat_template
    assert export.verify_gguf(gguf, sft, template)["ok"]
    sft["parity_samples"][0]["completion_ids"] = [0]
    result = export.verify_gguf(gguf, sft, template + " ")
    assert not result["ok"] and len(result["problems"]) == 2
