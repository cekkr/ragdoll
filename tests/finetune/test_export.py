from __future__ import annotations

import dataclasses
import json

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


def test_stage_base_links_weights_and_never_writes_into_the_base(tmp_path):
    import json

    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"weights")
    (base / "chat_template.jinja").write_text("BASE")
    (base / "tokenizer_config.json").write_text(json.dumps({"chat_template": "BASE", "x": 1}))
    (base / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 32}}))
    (base / ".gitattributes").write_text("")
    staged = export.stage_base(base, "TRAINING", tmp_path / "staged")
    assert (staged / "model.safetensors").is_symlink()
    assert not (staged / ".gitattributes").exists()
    assert (staged / "chat_template.jinja").read_text() == "TRAINING"
    assert json.loads((staged / "tokenizer_config.json").read_text())["chat_template"] == "TRAINING"
    assert (base / "chat_template.jinja").read_text() == "BASE"
    assert json.loads((base / "tokenizer_config.json").read_text())["chat_template"] == "BASE"
    assert export.text_layers(staged) == 32


def test_missing_imatrix_tool(tmp_path):
    with pytest.raises(export.ExportError, match="llama-imatrix"):
        export.imatrix_tool(tmp_path)


def test_calibration_text_uses_train_steps_in_hash_order(tmp_path):
    rows = [
        {"record": f"r{i}", "step": 0, "prompt_ids": [i] * 5, "completion_ids": [9]}
        for i in range(10)
    ]
    (tmp_path / "sft-train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "sft-validation.jsonl").write_text(json.dumps({**rows[0], "record": "v"}) + "\n")

    def detokenize(ids):
        return " ".join(map(str, ids))

    text, summary = export.calibration_text(tmp_path, detokenize, tokens=13)
    assert summary["steps"] == 3 and summary["tokens"] == 18
    again, _ = export.calibration_text(tmp_path, detokenize, tokens=13)
    assert again == text and len(text.split("\n\n")) == 3
    with pytest.raises(export.ExportError, match="fewer than"):
        export.calibration_text(tmp_path, detokenize, tokens=1000)


def test_control_export_settings():
    from ragdoll.config import ConfigError, ExportConfig

    assert ExportConfig(control=True, sft_run="s").control
    for bad in (
        {"control": True, "train_run": "t", "sft_run": "s"},
        {"control": True},
        {"train_run": "t", "sft_run": "s"},
    ):
        with pytest.raises(ConfigError):
            ExportConfig(**bad)


@pytest.mark.model
def test_train_and_export_tiny_model_with_real_tokenizer(
    reference_inference_config: InferenceConfig, tmp_path, monkeypatch
):
    """sft → train → export (fine-tuned and control) → load, on a tiny Qwen3.5 with the real
    tokenizer and template, so the llama.cpp conversion and verification run for real."""
    import json
    import shutil

    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("gguf")
    from ragdoll import paths
    from ragdoll.backends.gguf import GGUFModel
    from ragdoll.config import run_config_from_dict
    from ragdoll.dataset import build
    from ragdoll.engine import wordpack
    from ragdoll.finetune import sft, train

    # The independent cheetah integration tests exercise the real database.
    monkeypatch.setattr(train, "reset_training_database", lambda *_: {"reset": True})

    real = paths.reference_model_dir()
    if not (real / "config.json").is_file() or (real / "tokenizer.json").stat().st_size < 1_000_000:
        pytest.skip("base model config/tokenizer files missing (setup_env.sh --with-base)")
    try:
        export.llama_tools(paths.LLAMA_CPP_DIR)
    except export.ExportError:
        pytest.skip("llama.cpp not built (setup_env.sh --with-llama-cpp)")
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))

    config = json.loads((real / "config.json").read_text())
    config["text_config"].update(
        hidden_size=256, intermediate_size=512, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=64, linear_key_head_dim=64, linear_value_head_dim=64,
        linear_num_key_heads=2, linear_num_value_heads=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
    )  # fmt: skip
    config["vision_config"].update(
        depth=1, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=256
    )
    architectures = config.pop("architectures")
    config.pop("transformers_version", None)
    tiny = transformers.Qwen3_5Config(**config)
    tiny.architectures = architectures
    torch.manual_seed(0)
    base = tmp_path / "base"
    transformers.Qwen3_5ForConditionalGeneration(tiny).to(torch.bfloat16).save_pretrained(base)
    for path in real.iterdir():
        skip = "safetensors" in path.name or path.name in ("config.json", ".gitattributes")
        if path.is_file() and not skip:
            shutil.copy2(path, base / path.name)

    dataset = run_config_from_dict(
        {
            "name": "worlds",
            "kind": "dataset",
            "seed": 1,
            "dataset": {"allowed_licences": ["Apache-2.0"], "worlds": {"count": 3, "questions": 1}},
        }
    )
    dataset_dir, ok = build.build(dataset)
    assert ok
    with GGUFModel(reference_inference_config, vocab_only=True) as tokenizer:
        sft_dir, complete = sft.run(
            run_config_from_dict(
                {"name": "sft", "kind": "finetune", "sft": {"dataset_dir": str(dataset_dir)}}
            ),
            tokenizer=tokenizer,
        )
    assert complete
    assert json.loads((sft_dir / sft.SFT_REPORT).read_text())["tokenizer"]["architecture"]
    train_dir, ok = train.run(
        run_config_from_dict(
            {
                "name": "train",
                "kind": "finetune",
                "train": {
                    "sft_dir": str(sft_dir),
                    "base_model_dir": str(base),
                    "device": "cpu",
                    "max_steps": 2,
                    "grad_accumulation": 2,
                    "learning_rate": 1e-3,
                },
            }
        )
    )
    assert ok
    # The base checkpoint's own template renders every sample like the GGUF's.
    template = json.loads((train_dir / train.TRAIN_REPORT).read_text())["parity"]["template"]
    assert template["compared"] > 0 and template["differ"] == []

    words_file = tmp_path / "source.sqlite3"
    entry = {"word": "weight", "lang": "en", "pos": "noun", "senses": [], "forms": []}
    entry |= {"synonyms": [], "translations": [("it", "peso", "")]}
    wordpack.build([entry], None, {}, words_file)
    hashes = []
    imatrix = {"imatrix": True, "imatrix_chunks": 4, "imatrix_ctx": 128}
    for name, settings in (
        (
            "ft",
            {
                "train_dir": str(train_dir),
                "bf16_scratch_dir": str(tmp_path),
                "words_file": str(words_file),
            },
        ),
        ("control", {"control": True, "sft_dir": str(sft_dir)}),
        ("control-imatrix", {"control": True, "sft_dir": str(sft_dir), **imatrix}),
    ):
        run_config = run_config_from_dict(
            {"name": name, "kind": "finetune", "export": {"base_model_dir": str(base), **settings}}
        )
        out, verified = export.run(run_config)
        report = json.loads((out / export.EXPORT_REPORT).read_text())
        assert verified, report["verification"]
        assert report["verification"]["block_count"] == 4
        assert report["verification"]["imatrix"] == ("imatrix" in settings)
        if "imatrix" in settings:
            assert report["imatrix"]["tokens"] >= 4 * 128 and (out / export.IMATRIX_FILE).is_file()
        else:
            assert report["imatrix"] is None
        shipped = out / wordpack.WORDS_FILE
        assert shipped.exists() == (report["words"] is not None) == ("words_file" in settings)
        if report["words"]:
            assert report["words"]["sha256"] == wordpack.file_sha256(shipped)
            assert (out / wordpack.NOTICE_FILE).is_file()
        assert not (out / export.MERGED_DIR).exists() and not (out / export.BF16_GGUF).exists()
        assert not list(tmp_path.glob(f"{out.name}-*"))
        model_config = InferenceConfig(gguf_path=out / "model.gguf", n_ctx=512, max_tokens=4)
        with GGUFModel(model_config) as model:
            assert model.chat([{"role": "user", "content": "Hi"}]).completion_tokens > 0
        hashes.append(report["gguf_sha256"])
    assert len(set(hashes)) == 3
    assert (base / "chat_template.jinja").read_text() == (real / "chat_template.jinja").read_text()


def test_disk_needs_and_check(tmp_path, monkeypatch):
    from collections import namedtuple

    from ragdoll.finetune import export

    gb = 10**9
    runs = tmp_path / "runs" / "finetune"  # need not exist yet
    assert export.disk_needs(20 * gb, runs, control=False, scratch_dir=None) == {
        tmp_path: 46_400_000_000
    }
    assert export.disk_needs(20 * gb, runs, control=True, scratch_dir=tmp_path) == {
        tmp_path: 26_400_000_000
    }
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(export.shutil, "disk_usage", lambda p: usage(0, 0, 40 * gb))
    with pytest.raises(export.ExportError, match="40.0 GB free.*46.4 GB"):
        export.check_disk({tmp_path: 46_400_000_000})
    export.check_disk({tmp_path: 30 * gb})


def test_failed_guard_requires_explicit_experimental_export(tmp_path):
    from ragdoll.config import run_config_from_dict

    def run(**settings):
        return export.run(
            run_config_from_dict(
                {
                    "name": "candidate",
                    "kind": "finetune",
                    "export": {"train_dir": str(tmp_path), **settings},
                }
            )
        )

    path = tmp_path / export.TRAIN_REPORT
    result = {"settings": {"guarded_selection": True}}
    path.write_text(json.dumps(result))
    with pytest.raises(export.ExportError, match="missing guarded"):
        run(allow_failed_guard=True)
    path.write_text(json.dumps(result | {"guard_passed": False}))
    with pytest.raises(export.ExportError, match="failed guarded"):
        run()
    # With explicit opt-in, export continues to the adapter check.
    with pytest.raises(export.ExportError, match="has no adapter"):
        run(allow_failed_guard=True)
    path.write_text(json.dumps(result | {"guard_passed": True}))
    with pytest.raises(export.ExportError, match="has no adapter"):
        run()
    # Only the guarded choice was validated, so another step cannot be exported.
    (tmp_path / export.ADAPTER_DIR).mkdir()
    path.write_text(json.dumps(result | {"guard_passed": True, "best_step": 10}))
    with pytest.raises(export.ExportError, match="only the selected step"):
        run(step=20)


def test_export_takes_the_adapter_of_the_requested_step(tmp_path, monkeypatch):
    from ragdoll.config import ConfigError, run_config_from_dict
    from ragdoll.finetune.train import kept_adapter

    def settings(**export_settings):
        return run_config_from_dict(
            {"name": "candidate", "kind": "finetune", "export": export_settings}
        )

    train_dir, sft_dir, base = (tmp_path / name for name in ("train", "sft", "base"))
    for directory in (train_dir / export.ADAPTER_DIR, kept_adapter(train_dir, 4), sft_dir, base):
        directory.mkdir(parents=True)
        (directory / "adapter_config.json").write_text("{}")
    (base / "config.json").write_text("{}")
    (sft_dir / export.SFT_REPORT).write_text("{}")
    (sft_dir / export.TEMPLATE_FILE).write_text("")
    report = {"sft_dir": str(sft_dir), "base_model_dir": str(base), "best_step": 2}
    (train_dir / export.TRAIN_REPORT).write_text(json.dumps(report))
    merged = []

    class Stop(Exception):
        pass

    def merge(base_dir, adapter, *rest):
        merged.append(adapter)
        raise Stop

    monkeypatch.setenv("RAGDOLL_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(export, "llama_tools", lambda directory: (tmp_path, tmp_path))
    monkeypatch.setattr(export, "merge", merge)
    for name, chosen in (("best", {}), ("best-again", {"step": 2}), ("kept", {"step": 4})):
        config = settings(train_dir=str(train_dir), **chosen)
        with pytest.raises(Stop):
            export.run(dataclasses.replace(config, name=name))
    best = train_dir / export.ADAPTER_DIR
    assert merged == [best, best, kept_adapter(train_dir, 4)]
    with pytest.raises(export.ExportError, match=r"no adapter of step 3, only \[2, 4\]"):
        export.run(settings(train_dir=str(train_dir), step=3))
    with pytest.raises(ConfigError, match="step requires a training run"):
        settings(control=True, sft_dir=str(sft_dir), step=4)
