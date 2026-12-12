"""Merge a trained LoRA adapter into the base model and export a GGUF the engine can load.

    python -m ragdoll.finetune.export CONFIG     # kind = "finetune" with an [export] section

Steps, all in ``runs/finetune/<UTC>-<name>/``:

1. load the BF16 base on the CPU, apply ``adapter/`` of the ``[export]`` train
   run and merge it (``merged/``, safetensors) with the base's tokenizer and
   processor files — or, with ``control = true``, stage the unmodified base
   (``merged/`` of symlinks to its files, no copy);
2. write the chat template training used (``chat_template.jinja`` of the SFT
   run) into ``merged/``, so the GGUF carries the template its training
   prompts were rendered with;
3. ``convert_hf_to_gguf.py --no-mtp`` (llama.cpp) → ``model-bf16.gguf``;
   ``llama-quantize`` → ``model.gguf`` (``[export] quant``, default Q4_K_M).
   transformers does not load the base's multi-token-prediction head, so the
   merged model has none; ``--no-mtp`` keeps the converter from declaring one
   (the reference GGUF has none either);
4. verify ``model.gguf`` with llama.cpp (vocab only): architecture, block count
   (= the model's text layers), end-of-turn id and chat template equal to the
   SFT run's, and every SFT parity sample tokenizes to exactly the ids
   training used.

The control export exists because the quantization must match: the
reference GGUF was quantized by a third party with an importance matrix,
these exports without one, so a fine-tuned export is compared first with the
control export of the same base, settings and llama.cpp commit
(``configs/agentic-1k-control-export.toml``).

``export.json`` records the train run (or ``control``), base commit, llama.cpp
commit, files, sizes and the verification. ``[inference] gguf_run = "<this run's name>"``
then evaluates the model like any other GGUF. The merged model and the BF16
GGUF are deleted unless ``keep_intermediate``. Exit status: 0 exported and
verified, 1 verification failed (files kept), 2 config, model or tool error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from ragdoll import paths
from ragdoll.backends.gguf import BackendUnavailableError, GGUFModel, ModelLoadError
from ragdoll.config import (
    EXPORTED_GGUF,
    ConfigError,
    ExportConfig,
    InferenceConfig,
    RunConfig,
    add_override_argument,
    load_run_config,
)
from ragdoll.finetune.sft import SFT_REPORT, TEMPLATE_FILE
from ragdoll.finetune.train import ADAPTER_DIR, TRAIN_REPORT
from ragdoll.runs import create_run_dir, git_state, latest_run, write_json

EXPORT_REPORT = "export.json"
MERGED_DIR = "merged"
BF16_GGUF = "model-bf16.gguf"
#: Base-model files that are weights (not copied next to the merged weights).
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")


class ExportError(RuntimeError):
    """The export cannot run (missing adapter, tools or files)."""


def locate_train(settings: ExportConfig) -> Path:
    if settings.train_dir is not None:
        return settings.train_dir
    run = latest_run("finetune", settings.train_run or "")
    if run is None:
        raise ConfigError(f"export.train_run: no finetune run named {settings.train_run!r}")
    return run


def locate_sft_run(settings: ExportConfig) -> Path:
    if settings.sft_dir is not None:
        return settings.sft_dir
    run = latest_run("finetune", settings.sft_run or "")
    if run is None:
        raise ConfigError(f"export.sft_run: no finetune run named {settings.sft_run!r}")
    return run


def llama_tools(llama_cpp_dir: Path) -> tuple[Path, Path]:
    """``convert_hf_to_gguf.py`` and the ``llama-quantize`` binary of a llama.cpp checkout."""
    convert = llama_cpp_dir / "convert_hf_to_gguf.py"
    candidates = [
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "build" / "bin" / "Release" / "llama-quantize.exe",
        llama_cpp_dir / "llama-quantize",
    ]
    quantize = next((c for c in candidates if c.is_file()), None)
    if not convert.is_file() or quantize is None:
        raise ExportError(
            f"{llama_cpp_dir} lacks convert_hf_to_gguf.py or a built llama-quantize: "
            "run scripts/setup_env.sh --with-llama-cpp or set [export] llama_cpp_dir"
        )
    return convert, quantize


def merge(base_dir: Path, adapter_dir: Path, template: str, out_dir: Path) -> Path:
    """Merge ``adapter_dir`` into the base and save it with tokenizer files and ``template``."""
    import torch
    import transformers
    from peft import PeftModel

    config = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    cls = getattr(transformers, (config.get("architectures") or [""])[0], None)
    if cls is None:
        raise ExportError(f"transformers has no class for {config.get('architectures')}")
    base = cls.from_pretrained(str(base_dir), dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    for path in base_dir.iterdir():
        if (
            path.is_file()
            and not path.name.startswith(".")
            and not path.name.endswith(WEIGHT_SUFFIXES)
            and not path.name.endswith(".safetensors.index.json")
            and not (out_dir / path.name).exists()
        ):
            shutil.copy2(path, out_dir / path.name)
    write_template(out_dir, template)
    return out_dir


def stage_base(base_dir: Path, template: str, out_dir: Path) -> Path:
    """``out_dir`` with symlinks to every base file and ``template`` written in (control export)."""
    out_dir.mkdir()
    for path in base_dir.iterdir():
        if path.is_file() and not path.name.startswith("."):
            (out_dir / path.name).symlink_to(path.resolve())
    write_template(out_dir, template)
    return out_dir


def write_template(model_dir: Path, template: str) -> None:
    """Make ``template`` the chat template of ``model_dir`` (replacing links, never targets)."""
    target = model_dir / "chat_template.jinja"
    target.unlink(missing_ok=True)
    target.write_text(template, encoding="utf-8")
    tokenizer_config = model_dir / "tokenizer_config.json"
    if tokenizer_config.is_file():
        data = json.loads(tokenizer_config.read_text(encoding="utf-8"))
        if "chat_template" in data:
            data["chat_template"] = template
            tokenizer_config.unlink()
            tokenizer_config.write_text(json.dumps(data, indent=2), encoding="utf-8")


def text_layers(model_dir: Path) -> int | None:
    """Number of decoder layers in ``model_dir``'s ``config.json`` (text config if nested)."""
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    return config.get("text_config", config).get("num_hidden_layers")


def verify_gguf(
    gguf: Path, sft: dict[str, Any], template: str, layers: int | None = None
) -> dict[str, Any]:
    """What differs between ``gguf``'s tokenizer, template and layout and the SFT run's."""
    expected = sft["tokenizer"]
    problems: list[str] = []
    with GGUFModel(InferenceConfig(gguf_path=gguf), vocab_only=True) as model:
        architecture = model.architecture
        if expected.get("architecture") and architecture != expected["architecture"]:
            problems.append(f"architecture {architecture} != {expected['architecture']}")
        blocks = model.metadata.get(f"{architecture}.block_count")
        if layers is not None and blocks is not None and int(blocks) != layers:
            problems.append(f"block count {blocks} != {layers} text layers")
        if model.eos_id != expected["eos_id"]:
            problems.append(f"end-of-turn id {model.eos_id} != {expected['eos_id']}")
        if model.chat_template != template:
            problems.append("chat template differs from the one training used")
        mismatched = 0
        for sample in sft.get("parity_samples", []):
            for part in ("prompt", "completion"):
                if model.tokenize(sample[part]) != sample[f"{part}_ids"]:
                    mismatched += 1
        if mismatched:
            problems.append(f"{mismatched} parity sample parts tokenize differently")
    return {
        "ok": not problems,
        "problems": problems,
        "architecture": architecture,
        "block_count": None if blocks is None else int(blocks),
        "parity_samples": len(sft.get("parity_samples", [])),
    }


def run(config: RunConfig) -> tuple[Path, bool]:
    """Merge, convert, quantize and verify; returns (run dir, verified)."""
    if config.export is None:
        raise ConfigError('export needs kind = "finetune" and an [export] section')
    settings = config.export
    train_dir: Path | None = None
    if settings.control:
        sft_dir = locate_sft_run(settings)
        base_dir = settings.base_model_dir or paths.reference_model_dir()
    else:
        train_dir = locate_train(settings)
        train = json.loads((train_dir / TRAIN_REPORT).read_text(encoding="utf-8"))
        adapter = train_dir / ADAPTER_DIR
        if not adapter.is_dir():
            raise ExportError(f"{train_dir} has no {ADAPTER_DIR}/")
        sft_dir = Path(train["sft_dir"])
        base_dir = settings.base_model_dir or Path(train["base_model_dir"])
    sft = json.loads((sft_dir / SFT_REPORT).read_text(encoding="utf-8"))
    template = (sft_dir / TEMPLATE_FILE).read_text(encoding="utf-8")
    if not (base_dir / "config.json").is_file():
        raise ExportError(f"{base_dir} has no config.json (scripts/setup_env.sh --with-base)")
    llama_cpp_dir = settings.llama_cpp_dir or paths.LLAMA_CPP_DIR
    convert, quantize = llama_tools(llama_cpp_dir)

    run_dir = create_run_dir(config)
    if settings.control:
        merged = stage_base(base_dir, template, run_dir / MERGED_DIR)
    else:
        merged = merge(base_dir, adapter, template, run_dir / MERGED_DIR)
    bf16 = run_dir / BF16_GGUF
    final = run_dir / EXPORTED_GGUF
    subprocess.run(
        [sys.executable, str(convert), str(merged), "--outfile", str(bf16), "--outtype", "bf16"]
        + ["--no-mtp"],
        check=True,
    )
    subprocess.run([str(quantize), str(bf16), str(final), settings.quant], check=True)
    verification = verify_gguf(final, sft, template, layers=text_layers(merged))
    report = {
        "control": settings.control,
        "train_dir": None if train_dir is None else str(train_dir),
        "sft_dir": str(sft_dir),
        "dataset_version": sft.get("dataset_version"),
        "base_model_dir": str(base_dir),
        "base_model_commit": git_state(base_dir).get("commit"),
        "llama_cpp_commit": git_state(llama_cpp_dir).get("commit"),
        "quant": settings.quant,
        "gguf": EXPORTED_GGUF,
        "gguf_bytes": final.stat().st_size,
        "gguf_sha256": _sha256(final),
        "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "verification": verification,
        "kept_intermediate": settings.keep_intermediate or not verification["ok"],
    }
    if not report["kept_intermediate"]:
        shutil.rmtree(merged)
        bf16.unlink()
    write_json(run_dir / EXPORT_REPORT, report)
    return run_dir, verification["ok"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.finetune.export",
        description="Merge a LoRA adapter, convert and quantize to GGUF, and verify it.",
    )
    parser.add_argument("config", type=Path)
    add_override_argument(parser)
    args = parser.parse_args(argv)
    try:
        run_dir, ok = run(load_run_config(args.config, args.overrides))
    except (
        ConfigError,
        ExportError,
        ModelLoadError,
        BackendUnavailableError,
        OSError,
        ValueError,
        ImportError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report = json.loads((run_dir / EXPORT_REPORT).read_text(encoding="utf-8"))
    if not ok:
        print(f"verification failed: {report['verification']['problems']}", file=sys.stderr)
        return 1
    print(f"exported {run_dir / EXPORTED_GGUF} ({report['gguf_bytes']} bytes), verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
