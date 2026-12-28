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
   With ``[export] imatrix = true`` an importance matrix is computed first:
   ``calibration.txt`` holds train-split SFT steps (prompt and completion,
   detokenized with the BF16 GGUF, in a fixed hash order) until
   ``imatrix_chunks`` × ``imatrix_ctx`` tokens are reached; ``llama-imatrix``
   writes ``imatrix.gguf`` and ``llama-quantize --imatrix`` uses it. Only the
   train split calibrates (never validation or test), and the fine-tuned and
   control exports must use the same setting to stay comparable;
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
import os
import shutil
import subprocess
import sys
import tempfile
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
from ragdoll.engine.wordpack import WordPack, ship
from ragdoll.finetune.sft import SFT_REPORT, TEMPLATE_FILE, sft_file
from ragdoll.finetune.train import ADAPTER_DIR, TRAIN_REPORT, saved_adapters
from ragdoll.runs import create_run_dir, git_state, latest_run, write_json

EXPORT_REPORT = "export.json"
MERGED_DIR = "merged"
BF16_GGUF = "model-bf16.gguf"
CALIBRATION_FILE = "calibration.txt"
IMATRIX_FILE = "imatrix.gguf"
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


def imatrix_tool(llama_cpp_dir: Path) -> Path:
    """The ``llama-imatrix`` binary of a llama.cpp build."""
    candidates = [
        llama_cpp_dir / "build" / "bin" / "llama-imatrix",
        llama_cpp_dir / "build" / "bin" / "Release" / "llama-imatrix.exe",
        llama_cpp_dir / "llama-imatrix",
    ]
    found = next((c for c in candidates if c.is_file()), None)
    if found is None:
        raise ExportError(
            f"{llama_cpp_dir} has no built llama-imatrix: run scripts/setup_env.sh "
            "--with-llama-cpp (it builds llama-quantize and llama-imatrix)"
        )
    return found


def calibration_text(sft_dir: Path, detokenize: Any, tokens: int) -> tuple[str, dict[str, Any]]:
    """Train-split SFT steps as text, in ``sha256(record:step)`` order, ≥ ``tokens`` tokens.

    Returns the text and a summary (steps, tokens, SHA-256 of the text).
    """
    path = sft_dir / sft_file("train")
    if not path.is_file():
        raise ExportError(f"{sft_dir} has no {path.name}: the imatrix calibrates on train steps")
    steps = []
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            key = hashlib.sha256(f"{row['record']}:{row['step']}".encode()).hexdigest()
            steps.append((key, row["prompt_ids"] + row["completion_ids"]))
    steps.sort(key=lambda s: s[0])
    parts, total = [], 0
    for _key, ids in steps:
        if total >= tokens:
            break
        parts.append(detokenize(ids))
        total += len(ids)
    if total < tokens:
        raise ExportError(
            f"{path.name} has {total} tokens, fewer than the {tokens} the imatrix needs: "
            "lower [export] imatrix_chunks or imatrix_ctx"
        )
    text = "\n\n".join(parts)
    summary = {
        "steps": len(parts),
        "tokens": total,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    return text, summary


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
    gguf: Path,
    sft: dict[str, Any],
    template: str,
    layers: int | None = None,
    imatrix: bool | None = None,
) -> dict[str, Any]:
    """What differs between ``gguf``'s tokenizer, template and layout and the SFT run's.

    ``imatrix`` (when not ``None``) also checks whether the file records an
    importance matrix (``quantize.imatrix.*`` metadata).
    """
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
        has_imatrix = any(k.startswith("quantize.imatrix") for k in model.metadata)
        if imatrix is not None and has_imatrix != imatrix:
            problems.append(
                "quantized with an importance matrix" if has_imatrix else "no importance matrix"
            )
    return {
        "imatrix": has_imatrix,
        "ok": not problems,
        "problems": problems,
        "architecture": architecture,
        "block_count": None if blocks is None else int(blocks),
        "parity_samples": len(sft.get("parity_samples", [])),
    }


#: Size of a Q4_K_M file relative to the BF16 weights, rounded up (5.7 of 19.3 GB).
QUANT_SHARE = 0.32
#: Free space kept beyond the estimate.
DISK_MARGIN = 1.05


def _existing(path: Path) -> Path:
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def disk_needs(
    weights_bytes: int, runs_root: Path, *, control: bool, scratch_dir: Path | None
) -> dict[Path, int]:
    """Bytes the export writes per filesystem (keyed by an existing directory on it).

    The merged model (none for a control: links to the base) and the BF16 GGUF are each
    about the size of the base's weights; the quantized GGUF about :data:`QUANT_SHARE` of it.
    """
    runs = _existing(runs_root)
    needs = {runs: (0 if control else weights_bytes) + int(weights_bytes * QUANT_SHARE)}
    bf16_on = runs if scratch_dir is None else _existing(scratch_dir)
    for place in list(needs):
        if place.stat().st_dev == bf16_on.stat().st_dev:
            bf16_on = place
    needs[bf16_on] = needs.get(bf16_on, 0) + weights_bytes
    return needs


def check_disk(needs: dict[Path, int]) -> None:
    """Refuse to start an export that would fill a disk halfway through (exit 2)."""
    for place, needed in needs.items():
        free = shutil.disk_usage(place).free
        if free < needed * DISK_MARGIN:
            raise ExportError(
                f"not enough free space on the filesystem of {place}: "
                f"{free / 1e9:.1f} GB free, the export needs about {needed / 1e9:.1f} GB "
                "(merged model, BF16 GGUF and quantized GGUF); free space or set "
                "[export] bf16_scratch_dir"
            )


def run(config: RunConfig) -> tuple[Path, bool]:
    """Merge, convert, quantize and verify; returns (run dir, verified)."""
    if config.export is None:
        raise ConfigError('export needs kind = "finetune" and an [export] section')
    settings = config.export
    train_dir: Path | None = None
    guard_passed = None
    step = settings.step
    if settings.control:
        sft_dir = locate_sft_run(settings)
        base_dir = settings.base_model_dir or paths.reference_model_dir()
    else:
        train_dir = locate_train(settings)
        train = json.loads((train_dir / TRAIN_REPORT).read_text(encoding="utf-8"))
        guard_passed = train.get("guard_passed")
        if train.get("settings", {}).get("guarded_selection") and guard_passed is None:
            raise ExportError(f"{train_dir}: missing guarded selection result")
        if guard_passed is False:
            if not settings.allow_failed_guard:
                raise ExportError(
                    "candidate failed guarded validation. For evaluation only, "
                    "set export.allow_failed_guard=true"
                )
            print("Warning: candidate failed guarded validation. Evaluation only.", file=sys.stderr)
        adapter = train_dir / ADAPTER_DIR
        if step is None:
            step = train.get("best_step")
        elif step != train.get("best_step"):
            if train.get("settings", {}).get("guarded_selection"):
                raise ExportError("export.step: only the selected step passed guarded validation")
            saved = saved_adapters(train_dir)
            if step not in saved:
                raise ExportError(f"{train_dir} has no adapter of step {step}, only {list(saved)}")
            adapter = saved[step]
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
    imatrix_bin = imatrix_tool(llama_cpp_dir) if settings.imatrix else None
    weights = sum(f.stat().st_size for f in base_dir.glob("*.safetensors"))
    check_disk(
        disk_needs(
            weights,
            paths.runs_dir() / config.kind,
            control=settings.control,
            scratch_dir=settings.bf16_scratch_dir,
        )
    )

    if settings.words_file is not None:
        WordPack(settings.words_file).close()  # a bad file fails before the long part

    run_dir = create_run_dir(config)
    if settings.control:
        merged = stage_base(base_dir, template, run_dir / MERGED_DIR)
    else:
        merged = merge(base_dir, adapter, template, run_dir / MERGED_DIR)
    bf16 = run_dir / BF16_GGUF
    scratch = None
    if settings.bf16_scratch_dir is not None:
        scratch = Path(tempfile.mkdtemp(prefix=f"{run_dir.name}-", dir=settings.bf16_scratch_dir))
        bf16.symlink_to(scratch / BF16_GGUF)
    final = run_dir / EXPORTED_GGUF
    subprocess.run(
        [sys.executable, str(convert), str(merged), "--outfile", str(bf16), "--outtype", "bf16"]
        + ["--no-mtp"],
        check=True,
    )
    imatrix: dict[str, Any] | None = None
    quantize_args = [str(quantize)]
    if imatrix_bin is not None:
        needed = settings.imatrix_chunks * settings.imatrix_ctx
        with GGUFModel(InferenceConfig(gguf_path=bf16), vocab_only=True) as vocab:
            text, imatrix = calibration_text(sft_dir, vocab.detokenize, needed)
        calibration = run_dir / CALIBRATION_FILE
        calibration.write_text(text, encoding="utf-8")
        matrix = run_dir / IMATRIX_FILE
        subprocess.run(
            [str(imatrix_bin), "-m", str(bf16), "-f", str(calibration), "-o", str(matrix)]
            + ["--chunks", str(settings.imatrix_chunks), "-c", str(settings.imatrix_ctx)],
            check=True,
        )
        imatrix.update(
            chunks=settings.imatrix_chunks,
            ctx=settings.imatrix_ctx,
            file=IMATRIX_FILE,
            file_sha256=_sha256(matrix),
        )
        quantize_args += ["--imatrix", str(matrix)]
    subprocess.run([*quantize_args, str(bf16), str(final), settings.quant], check=True)
    verification = verify_gguf(
        final, sft, template, layers=text_layers(merged), imatrix=settings.imatrix
    )
    words = None if settings.words_file is None else ship(settings.words_file, run_dir)
    report = {
        "control": settings.control,
        "guard_passed": guard_passed,
        "train_dir": None if train_dir is None else str(train_dir),
        "step": step,
        "sft_dir": str(sft_dir),
        "dataset_version": sft.get("dataset_version"),
        "base_model_dir": str(base_dir),
        "base_model_commit": git_state(base_dir).get("commit"),
        "llama_cpp_commit": git_state(llama_cpp_dir).get("commit"),
        "quant": settings.quant,
        "imatrix": imatrix,
        "gguf": EXPORTED_GGUF,
        "gguf_bytes": final.stat().st_size,
        "gguf_sha256": _sha256(final),
        "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "verification": verification,
        "words": words,
        "kept_intermediate": settings.keep_intermediate or not verification["ok"],
    }
    if not report["kept_intermediate"]:
        shutil.rmtree(merged)
        bf16.unlink()
        if scratch is not None:
            (scratch / BF16_GGUF).unlink()
            scratch.rmdir()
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
    os.environ.setdefault("USE_HUB_KERNELS", "0")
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
