"""LoRA fine-tuning of the BF16 base model on token-exact SFT data.

    python -m ragdoll.finetune.train CONFIG            # kind = "finetune" with a [train] section
    python -m ragdoll.finetune.train CONFIG --check    # load, verify, measure; train nothing

Reads an ``ragdoll.finetune.sft`` run (``sft-train.jsonl``, ``sft-validation.jsonl``,
``sft.json``) and trains LoRA adapters on the base model in
``[train] base_model_dir`` (default: ``ragdoll.paths.reference_model_dir()``,
filled by ``scripts/setup_env.sh --with-base``). Runs on any PyTorch device:
ROCm and CUDA builds both appear as ``cuda``; MPS and CPU work for tiny models.

- One example is one SFT step: ``prompt_ids + completion_ids``; the loss is the
  token-average cross-entropy over completion tokens only (prompt tokens carry
  no loss), averaged over the ``grad_accumulation`` examples of an optimizer
  step. Optional first_token_weight weights the first completion token of each
  example during optimization. plan_action_weight adds weight at the query/answer
  decision in a plan. Validation always uses uniform token weights.
  Only the completion logits are computed (``logits_to_keep``), which
  keeps memory independent of the 248k-token vocabulary for long prompts.
- LoRA adapters go on every ``nn.Linear`` whose module name fully matches
  ``[train] lora_targets`` (default: attention, linear-attention and MLP
  projections of the language model; never the vision tower or ``lm_head``).
  Adapter weights are float32. The base uses BF16, or NF4 with BF16 compute
  when ``load_in_4bit`` is enabled.
- AdamW, linear warmup then cosine decay, gradient clipping, gradient
  checkpointing; examples are shuffled per epoch with the run seed. On a CUDA
  or ROCm GPU, free memory keeps the activations of as many layers as fit
  instead of recomputing them (``keep_activations``, ragdoll.finetune.activations).
- Rolling checkpoints are copied to main memory and written by a second thread
  while the next step trains.
- Before training the base model's Hugging Face tokenizer is checked against
  the llama.cpp ids of ``sft.json``'s parity samples: a mismatch means the
  exported GGUF would tokenize differently than training did, so training stops.
- Every fresh run resets the training-only cheetah database after parity
  checks, including warm starts. Recovery and ``--check`` never reset it.
- ``mixed_batches`` interleaves each objective in proportion to its epoch
  count. By default the lowest token-average validation loss wins.
  Alternatively, ``batch_source`` reserves ``source_examples`` per step for
  one source and reports validation losses by source and objective.
  ``feedback_per_group`` runs greedy step checks, adjusts relative loss weights
  from train failures and ranks checkpoints by validation errors then loss.
  With ``feedback_keep_initial``, step zero wins ties on validation errors.
  ``guarded_selection`` prioritizes generated graph accuracy and refusals,
  then preservation of graph losses, then relative loss across objectives.

Writes to ``runs/finetune/<UTC>-<name>/``: ``adapter/`` (selected
checkpoint), ``adapter-last/``, ``train_log.jsonl`` (every optimizer step and
evaluation), ``train.json`` (settings, data, base model commit, devices,
library versions, losses, durations). With ``transcript_every`` (default 50)
also ``examples.jsonl`` (loss, reference reply and wrongly predicted tokens of
every example) and readable ``transcripts/`` (ragdoll.finetune.transcript).
``--check`` writes ``check.json`` instead:
LoRA modules, parameter counts, parity, peak memory and seconds for two
optimizer steps on the longest examples, the first planned step timed with and
without kept activations, and an estimate of the full run.
Both reports hold ``mix``: how much of the data the planned steps see, by source.
Exit status: 0 done, 1 tokenizer mismatch, 2 config, data or model error.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from time import monotonic
from typing import Any, Self

from ragdoll import paths
from ragdoll.config import (
    ConfigError,
    RunConfig,
    TrainConfig,
    add_override_argument,
    config_to_dict,
    load_run_config,
)
from ragdoll.engine.cheetah import CheetahGraphStore, LocalCheetahServer
from ragdoll.engine.store import GraphStoreError
from ragdoll.finetune import selection
from ragdoll.finetune.activations import Keeper, random_state, restore_random_state
from ragdoll.finetune.feedback import Feedback
from ragdoll.finetune.sft import SFT_REPORT, SFT_VERSION, sft_file
from ragdoll.finetune.transcript import EXAMPLES_FILE, ExampleLog, Seen
from ragdoll.records import record_source
from ragdoll.runs import (
    RUN_RECORD_FILE,
    create_run_dir,
    git_state,
    latest_run,
    package_versions,
    write_json,
)

TRAIN_REPORT = "train.json"
CHECK_REPORT = "check.json"
TRAIN_LOG = "train_log.jsonl"
ADAPTER_DIR = "adapter"
LAST_ADAPTER_DIR = "adapter-last"
KEPT_ADAPTERS_DIR = "adapters"
CHECKPOINT = "checkpoint.pt"
TRAIN_DATABASE = "ragdoll_finetune"


class TrainError(RuntimeError):
    """Training cannot start or continue (bad data, model or environment)."""


@dataclass
class Example:
    prompt_ids: list[int]
    completion_ids: list[int]
    #: ``<record>:<step>`` of the SFT row (orders the validation subset).
    key: str = ""
    objective: str = ""
    #: Where the example comes from (``sft.step_source``; older exports: from the record id).
    source: str = ""
    #: Training-only multiplier, normalized within each optimizer step.
    loss_scale: float = 1.0
    action_index: int | None = None
    passage_answer_index: int | None = None

    def emphasis(self, action_weight: float, answer_weight: float) -> tuple[int, float]:
        """Completion position and extra weight, zero for uniform loss."""
        if self.action_index is not None:
            return self.action_index, action_weight - 1
        if self.passage_answer_index is not None:
            return self.passage_answer_index, answer_weight - 1
        return 0, 0.0

    @property
    def tokens(self) -> int:
        return len(self.prompt_ids) + len(self.completion_ids)


def locate_sft(settings: TrainConfig) -> Path:
    if settings.sft_dir is not None:
        return settings.sft_dir
    run = latest_run("finetune", settings.sft_run or "")
    if run is None:
        raise ConfigError(f"train.sft_run: no finetune run named {settings.sft_run!r}")
    return run


def load_sft(
    sft_dir: Path, *, require_actions: bool = False
) -> tuple[dict[str, Any], dict[str, list[Example]]]:
    """``sft.json`` and the examples of each exported split."""
    report_path = sft_dir / SFT_REPORT
    if not report_path.is_file():
        raise TrainError(f"{sft_dir} is not an sft run (no {SFT_REPORT})")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("version") != SFT_VERSION:
        raise TrainError(f"{report_path}: sft version {report.get('version')} != {SFT_VERSION}")
    splits: dict[str, list[Example]] = {}
    for split in report["splits"]:
        if split not in ("train", "validation"):
            raise TrainError(f"unexpected SFT split {split!r}")
        examples = []
        with (sft_dir / sft_file(split)).open(encoding="utf-8") as lines:
            for line in lines:
                row = json.loads(line)
                if row.get("split", split) != split:
                    raise TrainError(f"SFT row in wrong split: {split}")
                key = f"{row.get('record', '')}:{row.get('step', '')}"
                answer = row.get("passage_answer_index")
                if answer is not None and (
                    split != "train"
                    or row.get("kind") != "answer"
                    or str(row.get("source")).partition(":")[0] != "musique"
                    or type(answer) is not int
                    or not 0 <= answer < len(row["completion_ids"]) - 1
                ):
                    raise TrainError(f"{key}: invalid passage_answer_index")
                action = row.get("action_index")
                if action is not None and (
                    row.get("kind") != "plan"
                    or type(action) is not int
                    or not 0 <= action < len(row["completion_ids"]) - 1
                ):
                    raise TrainError(f"{key}: invalid plan action_index")
                if (
                    require_actions
                    and split == "train"
                    and row.get("kind") == "plan"
                    and action is None
                ):
                    raise TrainError(f"{key}: plan_action_weight needs action_index, re-export SFT")
                examples.append(
                    Example(
                        row["prompt_ids"],
                        row["completion_ids"],
                        key,
                        row.get("objective", ""),
                        row.get("source") or record_source(key),
                        action_index=action,
                        passage_answer_index=answer,
                    )
                )
        splits[split] = examples
    if not splits.get("train"):
        raise TrainError(f"{sft_dir}: no train examples")
    if require_actions and not any(e.action_index is not None for e in splits["train"]):
        raise TrainError("plan_action_weight requires training plans with action_index")
    return report, splits


def validation_subset(examples: list[Example], limit: int | None) -> list[Example]:
    """The first ``limit`` validation examples in ``sha256(key)`` order (all without one)."""
    if limit is None or limit >= len(examples):
        return examples
    ordered = sorted(examples, key=lambda e: hashlib.sha256(e.key.encode()).hexdigest())
    return ordered[:limit]


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warmup to 1, then cosine decay to 0 (``step`` counts from 0)."""
    if warmup and step < warmup:
        return (step + 1) / warmup
    span = max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / span)))


def schedule_factor(
    step: int, total: int, warmup: int, decay: dict[str, float] | None = None
) -> float:
    """:func:`lr_factor`, bent from a resumed step on (``[train] resume_lr_decay``).

    ``decay`` holds that ``step``, the factor there (``start``) and the ``power`` its
    remaining share is raised to.
    """
    factor = lr_factor(step, total, warmup)
    if decay is None or step < decay["step"]:
        return factor
    share = factor / lr_factor(int(decay["step"]), total, warmup)
    return decay["start"] * share ** decay["power"]


def interleave(shuffled: list[Example]) -> list[Example]:
    """Space each objective evenly through a permutation without dropping or repeating rows."""
    sizes = Counter(e.objective for e in shuffled)
    seen: Counter[str] = Counter()

    def position(example: Example) -> float:
        key = example.objective
        seen[key] += 1
        return (seen[key] - 0.5) / sizes[key]

    return sorted(shuffled, key=position)


def training_batches(
    train: list[Example],
    accumulation: int,
    seed: int,
    *,
    mixed: bool = False,
    batch_source: str | None = None,
    source_examples: int = 0,
) -> Iterator[list[Example]]:
    """Seeded data order, carrying a partial batch into the next shuffle."""
    rng = random.Random(seed)
    if batch_source is not None:
        selected = [e for e in train if e.source == batch_source]
        rest = [e for e in train if e.source != batch_source]
        other = accumulation - source_examples
        if not (0 < source_examples <= len(selected) and 0 < other <= len(rest)):
            raise TrainError(
                f"cannot fill a batch with {source_examples} from {batch_source!r} "
                f"and {other} others: found {len(selected)} and {len(rest)}"
            )
        # Cycle the pools independently. A smaller source cannot force an early
        # reshuffle of the rest, even when resuming midway through a permutation.
        chosen = training_batches(selected, source_examples, seed)
        others = training_batches(rest, other, seed + 1)
        while True:
            batch = next(chosen) + next(others)
            rng.shuffle(batch)
            yield batch
    remaining: list[Example] = []
    while True:
        if len(remaining) < accumulation:
            shuffled = list(train)
            rng.shuffle(shuffled)
            remaining += interleave(shuffled) if mixed else shuffled
        batch, remaining = remaining[:accumulation], remaining[accumulation:]
        yield batch


def planned_batches(
    train: list[Example], settings: TrainConfig, seed: int
) -> Iterator[list[Example]]:
    """:func:`training_batches` as ``[train]`` sets them."""
    return training_batches(
        train,
        settings.grad_accumulation,
        seed,
        mixed=settings.mixed_batches,
        batch_source=settings.batch_source,
        source_examples=settings.source_examples,
    )


def planned_mix(
    train: list[Example], settings: TrainConfig, seed: int, first: int, last: int
) -> dict[str, Any]:
    """What steps ``first`` + 1 to ``last`` will train on, by source.

    A long data set and a short run see only part of it. ``share`` is a source's part of the
    examples seen, ``available`` how many the data hold. ``coverage`` counts each example once.
    """
    stream = planned_batches(train, settings, seed)
    examples = [e for batch in islice(stream, first, last) for e in batch]
    available = Counter(e.source for e in train)
    seen = Counter(e.source for e in examples)
    return {
        "steps": [first + 1, last],
        "examples": len(examples),
        "tokens": sum(e.tokens for e in examples),
        "coverage": round(len({id(e) for e in examples}) / len(train), 4),
        "sources": {
            source: {
                "seen": seen[source],
                "share": round(seen[source] / max(1, len(examples)), 4),
                "available": count,
            }
            for source, count in available.most_common()
        },
    }


def recovery_rows(
    source: Path, config: RunConfig, checkpoint_step: int | None
) -> list[dict[str, Any]]:
    """Log through the rolling checkpoint or the best legacy adapter."""
    prior = json.loads((source / RUN_RECORD_FILE).read_text(encoding="utf-8"))["config"]
    # Older training runs used uniform completion weights.
    prior["train"].setdefault("first_token_weight", 1.0)
    prior["train"].setdefault("plan_action_weight", 1.0)
    prior["train"].setdefault("passage_answer_weight", 1.0)
    prior["train"].setdefault("mixed_batches", False)
    prior["train"].setdefault("batch_source", None)
    prior["train"].setdefault("source_examples", 0)
    prior["train"].setdefault("guarded_selection", False)
    prior["train"].setdefault("feedback_per_group", 0)
    prior["train"].setdefault("feedback_strength", 1.0)
    prior["train"].setdefault("feedback_keep_initial", False)
    prior["train"].setdefault("feedback_validation_seed", None)
    prior["train"].setdefault("feedback_passage_stages", False)
    prior["train"].setdefault("average_examples", False)
    prior["train"].setdefault("pass_tokens", 0)
    prior["train"].setdefault("cheetah_port", None)
    current = config_to_dict(config)
    train_settings = current["train"]
    recovery_settings = {
        "resume_from",
        "resume_learning_rate",
        "resume_lr_decay",
        "resume_new_data",
        "checkpoint_every",
        "checkpoint_interval_seconds",
        "checkpoint_eval",
        "max_hours",
        "transcript_every",
        "keep_adapters",
        "keep_activations",
        "gpu_reserve_gib",
    }
    if train_settings["resume_new_data"]:
        recovery_settings |= {"sft_dir", "sft_run"}
    if prior["seed"] != current["seed"] or {
        key: value for key, value in train_settings.items() if key not in recovery_settings
    } != {key: value for key, value in prior["train"].items() if key not in recovery_settings}:
        raise TrainError("train.resume_from requires the original training settings and seed")
    rows = []
    with (source / TRAIN_LOG).open(encoding="utf-8") as log:
        for line in log:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if log.read().strip("\0\r\n"):
                    raise TrainError(
                        f"{source}: damaged training log before its final row"
                    ) from None
                break
            if row["step"] != len(rows) + 1:
                raise TrainError(f"{source}: non-contiguous training log")
            rows.append(row)
            if len(rows) == checkpoint_step:
                return rows
    if checkpoint_step is not None:
        raise TrainError(f"{source}: training log ends before checkpoint step {checkpoint_step}")
    if not (source / ADAPTER_DIR / "adapter_model.safetensors").is_file():
        raise TrainError(f"{source}: no saved safetensors adapter")
    valid = [row for row in rows if row.get("validation_loss") is not None]
    if not valid:
        raise TrainError(f"{source}: no logged validation checkpoint")
    best = min(valid, key=lambda row: row["validation_loss"])
    return rows[: best["step"]]


def rescored_rows(
    rows: list[dict[str, Any]], best_step: int | None, loss: float | None, losses: dict[str, float]
) -> list[dict[str, Any]]:
    """Earlier log rows after a change of data: only the best step keeps a validation loss,
    measured on the new split. The others move to ``previous_validation_loss``."""
    changed = []
    for row in rows:
        row = dict(row)
        if "validation_loss" in row:
            row["previous_validation_loss"] = row.pop("validation_loss")
            row.pop("objective_losses", None)
        if row["step"] == best_step:
            row["validation_loss"] = loss
            if losses:
                row["objective_losses"] = losses
        changed.append(row)
    return changed


def reset_learning_rate(optimizer: Any, scheduler: Any, rate: float, factor: float) -> None:
    """Continue at ``rate`` where the schedule stands at ``factor``; its shape stays the same."""
    if factor <= 0:
        raise TrainError("train.resume_learning_rate: the schedule has already ended")
    for group in optimizer.param_groups:
        group["lr"], group["initial_lr"] = rate, rate / factor
    scheduler.base_lrs = [rate / factor for _ in scheduler.base_lrs]
    scheduler._last_lr = [rate for _ in scheduler.base_lrs]


def adapter_weights(model: Any) -> dict[str, Any]:
    """Independent CPU copies of the trainable adapter tensors."""
    from peft import get_peft_model_state_dict

    return {
        name: tensor.detach().to(device="cpu", copy=True)
        for name, tensor in get_peft_model_state_dict(model).items()
    }


def cpu_copy(value: Any) -> Any:
    """``value`` with every tensor in it copied to main memory."""
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(cpu_copy(item) for item in value)
    return value


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """Publish a complete checkpoint while keeping the previous one readable."""
    import torch

    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    parent = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)


class CheckpointWriter:
    """Writes one checkpoint at a time on its own thread, so the GPU does not wait for the disk.

    Leaving the context waits for the last one. A failed write stops the training at
    the next save or at the end.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint")
        self._pending: Future[None] | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: object, *_: object) -> None:
        self._pool.shutdown(wait=True)
        if kind is None:
            self.wait()

    def wait(self) -> None:
        pending, self._pending = self._pending, None
        if pending is not None:
            pending.result()

    def save(self, state: dict[str, Any], device: str, *, ready: dict[str, Any]) -> None:
        """``state`` is copied before this returns; ``ready`` must never change afterwards."""
        self.wait()
        snapshot = {**ready, **cpu_copy(state), "rng": random_state(device)}
        self._pending = self._pool.submit(save_checkpoint, self.path, snapshot)


def parity_problems(tokenizer: Any, samples: Sequence[dict[str, Any]]) -> list[str]:
    """Samples the Hugging Face ``tokenizer`` tokenizes differently than llama.cpp did."""
    problems = []
    for sample in samples:
        for part in ("prompt", "completion"):
            ids = tokenizer(sample[part], add_special_tokens=False)["input_ids"]
            if list(ids) != sample[f"{part}_ids"]:
                problems.append(f"{sample['record']} step {sample['step']} {part}")
    return problems


def template_differences(tokenizer: Any, samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Samples whose prompt the base model's own chat template renders differently.

    Training never uses that template (the ids come from the GGUF's, and the
    export writes the GGUF's into the merged model), so a difference is
    recorded, not refused: it says the GGUF repack and the base checkpoint
    disagree, which matters to anyone who prompts the merged model with
    ``apply_chat_template``. Samples written before ``sft.json`` kept their
    messages are not compared.
    """
    compared, differ = 0, []
    for sample in samples:
        if "messages" not in sample:
            continue
        compared += 1
        rendered = tokenizer.apply_chat_template(
            sample["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if rendered != sample["prompt"]:
            differ.append(f"{sample['record']} step {sample['step']}")
    return {"compared": compared, "differ": differ}


def pick_device(name: str) -> str:
    import torch

    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_info(device: str) -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        "device": device,
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "cuda": torch.version.cuda,
    }
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        info.update(name=props.name, memory_bytes=props.total_memory)
    return info


def load_base(base_dir: Path, settings: TrainConfig, device: str) -> Any:
    """The base model in BF16 (or 4-bit) on ``device``, class from its ``config.json``."""
    import torch
    import transformers

    config_path = base_dir / "config.json"
    if not config_path.is_file():
        raise TrainError(
            f"{base_dir} has no config.json: run scripts/setup_env.sh --with-base "
            "or set [train] base_model_dir"
        )
    architectures = json.loads(config_path.read_text(encoding="utf-8")).get("architectures") or []
    cls = getattr(transformers, architectures[0], None) if architectures else None
    if cls is None:
        raise TrainError(
            f"transformers {transformers.__version__} has no class {architectures!r} "
            f"for {base_dir}; upgrade transformers"
        )
    kwargs: dict[str, Any] = {"dtype": torch.bfloat16}
    if settings.load_in_4bit:
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = {"": device}
    model = cls.from_pretrained(str(base_dir), **kwargs)
    if not settings.load_in_4bit:
        model.to(device)
    model.config.use_cache = False
    return model


def lora_targets(model: Any, pattern: str) -> list[str]:
    """Names of the ``nn.Linear`` modules ``pattern`` fully matches."""
    import torch

    regex = re.compile(pattern)
    return [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and regex.fullmatch(name)
    ]


def kept_adapter(run_dir: Path, step: int) -> Path:
    """Where ``[train] keep_adapters`` puts the adapter of the validation at ``step``."""
    return run_dir / KEPT_ADAPTERS_DIR / f"step-{step:06d}"


def kept_step(adapter: Path) -> int | None:
    """The step of a directory made by :func:`kept_adapter`; ``None`` for any other."""
    match = re.fullmatch(r"step-(\d+)", adapter.name)
    return int(match[1]) if match and adapter.parent.name == KEPT_ADAPTERS_DIR else None


def saved_adapters(train_run: Path) -> dict[int, Path]:
    """Every adapter a finished run still has, by step: the kept ones, the best, the last."""
    report = json.loads((train_run / TRAIN_REPORT).read_text(encoding="utf-8"))
    found = {
        report.get("steps"): train_run / LAST_ADAPTER_DIR,
        report.get("best_step"): train_run / ADAPTER_DIR,
    }
    found |= {kept_step(path): path for path in (train_run / KEPT_ADAPTERS_DIR).glob("step-*")}
    return {
        step: path
        for step, path in sorted((s, p) for s, p in found.items() if s is not None)
        if (path / "adapter_config.json").is_file()
    }


def initial_adapter(settings: TrainConfig) -> Path | None:
    """The adapter directory ``[train] init_adapter`` names (a run directory: its ``adapter/``)."""
    if settings.init_run is not None:
        run = latest_run("finetune", settings.init_run)
        if run is None:
            raise TrainError(f"train.init_run: no finetune run named {settings.init_run!r}")
        settings = dataclasses.replace(settings, init_adapter=run, init_run=None)
    if settings.init_adapter is None:
        return None
    path = settings.init_adapter
    if not (path / "adapter_config.json").is_file() and (path / ADAPTER_DIR).is_dir():
        path = path / ADAPTER_DIR
    if not (path / "adapter_config.json").is_file():
        raise TrainError(f"train.init_adapter {settings.init_adapter} holds no LoRA adapter")
    return path


def add_lora(
    model: Any, settings: TrainConfig, seed: int, adapter_dir: Path | None = None
) -> tuple[Any, list[str]]:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model

    targets = lora_targets(model, settings.lora_targets)
    if not targets:
        raise TrainError(f"train.lora_targets {settings.lora_targets!r} matches no nn.Linear")
    if settings.gradient_checkpointing:
        kwargs = {"use_reentrant": False}
        if hasattr(model, "activation_checkpointing_enable"):  # transformers 5 name
            model.activation_checkpointing_enable(activation_checkpointing_kwargs=kwargs)
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
    torch.manual_seed(seed)
    if adapter_dir is None:
        lora = LoraConfig(
            r=settings.lora_r,
            lora_alpha=settings.lora_alpha,
            lora_dropout=settings.lora_dropout,
            target_modules=settings.lora_targets,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora)
    else:
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    return model, targets


def example_loss(
    model: Any,
    example: Example,
    device: str,
    *,
    first_token_weight: float = 1.0,
    plan_action_weight: float = 1.0,
    passage_answer_weight: float = 1.0,
    seen: list[Seen] | None = None,
) -> Any:
    """Weighted sum of cross-entropies of the completion tokens of ``example`` (a 0-dim tensor).

    ``seen`` collects the uniform mean loss and the most likely tokens for the debug log.
    """
    import torch
    import torch.nn.functional as F

    ids = torch.tensor([example.prompt_ids + example.completion_ids], device=device)
    keep = len(example.completion_ids) + 1
    try:
        logits = model(input_ids=ids, logits_to_keep=keep).logits
    except TypeError:  # a model without logits_to_keep
        logits = model(input_ids=ids).logits[:, -keep:]
    predicted = logits[0, :-1].float()
    target = torch.tensor(example.completion_ids, device=device)
    index, extra = example.emphasis(plan_action_weight, passage_answer_weight)
    if first_token_weight == 1.0 and not extra:
        total = weighted = F.cross_entropy(predicted, target, reduction="sum")
    else:
        losses = F.cross_entropy(predicted, target, reduction="none")
        total = losses.sum()
        weighted = total + (first_token_weight - 1) * losses[0]
        if extra:
            weighted = weighted + extra * losses[index]
    if seen is not None:
        mean = float(total.detach()) / len(example.completion_ids)
        seen.append(Seen(example, mean, predicted.argmax(-1).tolist()))
    return weighted


def passes(examples: Sequence[Example], pass_tokens: int) -> list[list[Example]]:
    """Group ``examples`` for one forward pass each, shortest first.

    A group holds at most ``pass_tokens`` tokens, padding included; a longer
    example goes alone. With 0 every example goes alone, in the given order.
    """
    if not pass_tokens:
        return [[example] for example in examples]
    groups: list[list[Example]] = []
    for example in sorted(examples, key=lambda e: e.tokens):
        if groups and example.tokens * (len(groups[-1]) + 1) <= pass_tokens:
            groups[-1].append(example)
        else:
            groups.append([example])
    return groups


def group_losses(
    model: Any,
    group: Sequence[Example],
    device: str,
    *,
    first_token_weight: float = 1.0,
    plan_action_weight: float = 1.0,
    passage_answer_weight: float = 1.0,
    seen: list[Seen] | None = None,
) -> Any:
    """:func:`example_loss` of every example of ``group``, from one forward pass (a 1-dim tensor).

    Padding goes on the right and needs no attention mask: every layer is causal
    (attention, convolution and recurrent state), so no real token sees it, and
    no loss is taken on it.
    """
    import torch
    import torch.nn.functional as F

    if len(group) == 1:
        loss = example_loss(
            model,
            group[0],
            device,
            first_token_weight=first_token_weight,
            plan_action_weight=plan_action_weight,
            passage_answer_weight=passage_answer_weight,
            seen=seen,
        )
        return loss.unsqueeze(0)
    width = max(e.tokens for e in group)
    ids = torch.zeros((len(group), width), dtype=torch.long)
    targets = torch.full((len(group), width), -100)
    weights = torch.ones((len(group), width))
    for row, example in enumerate(group):
        ids[row, : example.tokens] = torch.tensor(example.prompt_ids + example.completion_ids)
        first = len(example.prompt_ids) - 1
        targets[row, first : example.tokens - 1] = torch.tensor(example.completion_ids)
        weights[row, first] = first_token_weight
        index, extra = example.emphasis(plan_action_weight, passage_answer_weight)
        if extra:
            weights[row, first + index] += extra
    # Vocabulary scores only for completion tokens: ``logits_to_keep`` would score
    # each kept position in every row, gigabytes for many short examples.
    scored = targets != -100
    rows = scored.nonzero()[:, 0].to(device)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=ids.to(device)).last_hidden_state
    logits = base.get_output_embeddings()(hidden[scored.to(device)]).float()
    losses = F.cross_entropy(logits, targets[scored].to(device), reduction="none")
    if seen is not None:
        sizes = [len(e.completion_ids) for e in group]
        parts = zip(losses.detach().split(sizes), logits.argmax(-1).split(sizes), strict=True)
        for example, (part, best) in zip(group, parts, strict=True):
            seen.append(Seen(example, float(part.mean()), best.tolist()))
    losses = losses * weights[scored].to(device)
    return torch.zeros(len(group), device=device).index_add(0, rows, losses)


def evaluate_loss(
    model: Any,
    examples: Sequence[Example],
    device: str,
    pass_tokens: int = 0,
    seen: list[Seen] | None = None,
) -> float | None:
    """Token-average completion loss over ``examples`` (``None`` without examples)."""
    import torch

    if not examples:
        return None
    model.eval()
    total = 0.0
    tokens = 0
    with torch.no_grad():
        for group in passes(examples, pass_tokens):
            total += float(group_losses(model, group, device, seen=seen).sum())
            tokens += sum(len(e.completion_ids) for e in group)
    model.train()
    return total / tokens


def optimizer_step(
    model: Any,
    batch: Sequence[Example],
    optimizer: Any,
    scheduler: Any,
    settings: TrainConfig,
    device: str,
    seen: list[Seen] | None = None,
    keeper: Keeper | None = None,
) -> float:
    """One optimizer step over ``batch``; returns its weighted token-average loss.

    ``keeper`` chooses the layers each pass recomputes. If that runs out of memory,
    the step starts again with less of it.
    """
    import torch

    weight = settings.first_token_weight

    def mass(example: Example) -> float:
        _, extra = example.emphasis(settings.plan_action_weight, settings.passage_answer_weight)
        return len(example.completion_ids) + weight - 1 + extra

    normalizer = sum(e.loss_scale * (1 if settings.average_examples else mass(e)) for e in batch)

    def accumulate() -> float:
        total = 0.0
        for group in passes(batch, settings.pass_tokens):
            if keeper is not None:
                width = max(e.tokens for e in group)
                keeper.prepare(len(group) * width, sum(len(e.completion_ids) + 1 for e in group))
            denominators = [
                normalizer * (mass(e) if settings.average_examples else 1) / e.loss_scale
                for e in group
            ]
            losses = group_losses(
                model,
                group,
                device,
                first_token_weight=weight,
                plan_action_weight=settings.plan_action_weight,
                passage_answer_weight=settings.passage_answer_weight,
                seen=seen,
            )
            loss = (losses / torch.tensor(denominators, device=device)).sum()
            loss.backward()
            total += float(loss.detach())
        return total

    if keeper is None:
        total = accumulate()
    else:
        before = random_state(device)
        first = len(seen) if seen is not None else 0
        while True:
            keeper.start_step(optimizer)
            try:
                total = accumulate()
                break
            except torch.OutOfMemoryError:
                if not keeper.back_off():
                    raise
            # Outside the handler: its traceback would keep the activations alive.
            optimizer.zero_grad(set_to_none=True)
            if seen is not None:
                del seen[first:]
            if device == "cuda":
                torch.cuda.empty_cache()
            restore_random_state(before)
            print(f"out of GPU memory: repeating the step, keeping {keeper.share:.0%}", flush=True)
    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], settings.max_grad_norm
    )
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return total


def peak_memory(device: str) -> int | None:
    import torch

    if device == "cuda":
        return int(torch.cuda.max_memory_allocated())
    if device == "mps":
        return int(torch.mps.driver_allocated_memory())
    return None


def reset_training_database(port: int | None, run_dir: Path) -> dict[str, Any]:
    """Always reset the reserved scratch DB. Never take a name from serving settings."""
    with ExitStack() as stack:
        private = port is None
        if port is None:
            server = stack.enter_context(LocalCheetahServer(run_dir / "cheetah"))
            port = server.port
        with CheetahGraphStore("127.0.0.1", port, TRAIN_DATABASE) as store:
            store.reset()
            if store.info() is not None:
                raise TrainError("cheetah training metadata survived RESET_DB")
    return {"database": TRAIN_DATABASE, "private": private, "reset": True}


def validation_losses(
    model: Any,
    examples: list[Example],
    device: str,
    *,
    mixed: bool,
    by_source: bool = False,
    pass_tokens: int = 0,
    seen: list[Seen] | None = None,
) -> tuple[float | None, dict[str, float]]:
    """Keep the original token average while reporting each objective in one pass."""
    if not mixed and not by_source:
        return evaluate_loss(model, examples, device, pass_tokens, seen), {}
    groups: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        key = f"{example.source}/{example.objective}" if by_source else example.objective
        groups[key].append(example)
    losses = {}
    total = tokens = 0
    for name, group in groups.items():
        loss = evaluate_loss(model, group, device, pass_tokens, seen)
        if loss is None or not math.isfinite(loss):
            raise TrainError(f"invalid validation loss for {name}")
        losses[name] = loss
        n = sum(len(e.completion_ids) for e in group)
        tokens += n
        total += loss * n
    return (total / tokens if tokens else None), losses


def run(config: RunConfig, *, check: bool = False) -> tuple[Path, bool]:
    """Train (or ``check``) as ``[train]`` says; returns (run dir, success)."""
    if config.train is None:
        raise ConfigError('training needs kind = "finetune" and a [train] section')
    import torch
    from peft import set_peft_model_state_dict
    from transformers import AutoTokenizer

    settings = config.train
    sft_dir = locate_sft(settings)
    report, splits = load_sft(sft_dir, require_actions=settings.plan_action_weight != 1.0)
    if settings.passage_answer_weight != 1 and not any(
        e.passage_answer_index is not None for e in splits["train"]
    ):
        raise TrainError("passage_answer_weight requires cited MuSiQue answers, re-export SFT")
    train = splits["train"]
    validation = validation_subset(splits.get("validation", []), settings.validation_examples)
    if settings.mixed_batches:
        for split, examples in (("train", train), ("validation", validation)):
            objectives = {e.objective for e in examples}
            if "" in objectives or not {"evidence", "plan", "citation"} <= objectives:
                raise TrainError(
                    f"mixed_batches needs evidence, plan and citation objectives in {split}. "
                    "Re-export mixed SFT data and check validation_examples."
                )
    feedback = (
        Feedback(
            report,
            train,
            splits.get("validation", [])
            if settings.feedback_validation_seed is not None
            else validation,
            config.seed,
            validation_seed=settings.feedback_validation_seed,
            passage_stages=settings.feedback_passage_stages,
        )
        if settings.feedback_per_group
        else None
    )
    labels = selection.validation_records(report, validation) if settings.guarded_selection else {}
    accumulation = settings.grad_accumulation
    steps_per_epoch = math.ceil(len(train) / accumulation)
    total_steps = settings.max_steps or max(1, math.ceil(settings.epochs * steps_per_epoch))
    min_stop_step = math.ceil(settings.early_stopping_min_epochs * len(train) / accumulation)
    if settings.early_stopping_patience and not validation:
        raise TrainError("train early stopping requires a non-empty SFT validation split")
    if settings.early_stopping_patience and min_stop_step > total_steps:
        raise TrainError("early stopping minimum epochs exceed the planned training steps")
    previous_rows = []
    checkpoint = None
    legacy_adapter = None
    if settings.resume_from is not None:
        if check:
            raise TrainError("train.resume_from requires a training run")
        checkpoint_path = settings.resume_from / CHECKPOINT
        if checkpoint_path.is_file():
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        else:
            if settings.guarded_selection or feedback:
                raise TrainError(
                    "guarded_selection or feedback recovery requires the rolling checkpoint"
                )
            if (
                settings.resume_learning_rate is not None
                or settings.resume_lr_decay is not None
                or settings.resume_new_data
            ):
                raise TrainError("a new learning rate or new data require the rolling checkpoint")
            legacy_adapter = settings.resume_from / ADAPTER_DIR
        previous_rows = recovery_rows(
            settings.resume_from, config, None if checkpoint is None else checkpoint["step"]
        )
        if len(previous_rows) > total_steps:
            raise TrainError("the saved checkpoint exceeds the planned training steps")
    base_dir = settings.base_model_dir or paths.reference_model_dir()
    device = pick_device(settings.device)
    torch.manual_seed(config.seed)

    run_dir = create_run_dir(config)
    started = time.time()
    checkpoint_interval = settings.checkpoint_interval_seconds
    checkpoint_enabled = bool(settings.checkpoint_every or checkpoint_interval)
    next_checkpoint = monotonic() + checkpoint_interval
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir))
    mismatches = parity_problems(tokenizer, report.get("parity_samples", []))
    common: dict[str, Any] = {
        "sft_dir": str(sft_dir),
        "dataset_version": report.get("dataset_version"),
        "sft_tokenizer": report.get("tokenizer"),
        "base_model_dir": str(base_dir),
        "base_model_commit": git_state(base_dir).get("commit"),
        "settings": config_to_dict(config)["train"],
        "seed": config.seed,
        "hub_kernels": os.getenv("USE_HUB_KERNELS"),
        "device": device_info(device),
        "packages": package_versions(),
        "parity": {
            "samples": len(report.get("parity_samples", [])),
            "mismatches": mismatches,
            "template": template_differences(tokenizer, report.get("parity_samples", [])),
        },
        "examples": {split: len(examples) for split, examples in splits.items()},
    }
    # New data start their own share of the order; anything else is replayed from the first step.
    first = len(previous_rows) if settings.resume_new_data else 0
    common["mix"] = planned_mix(train, settings, config.seed, first, total_steps)
    print(json.dumps({"mix": common["mix"]}), flush=True)
    if mismatches:
        write_json(run_dir / (CHECK_REPORT if check else TRAIN_REPORT), {**common, "ok": False})
        return run_dir, False
    identity = {
        "sft_dir": str(sft_dir),
        "dataset_version": common["dataset_version"],
        "base_model_commit": common["base_model_commit"],
        "device": device,
    }
    new_data = {"sft_dir", "dataset_version"} if settings.resume_new_data else set()
    if checkpoint is not None and any(
        checkpoint["identity"].get(key) != value
        for key, value in identity.items()
        if key not in new_data
    ):
        raise TrainError("checkpoint dataset, base model, or device differs from this run")

    # A resumed warm start retains the original config for the compatibility
    # check. Prefer the saved adapter's LoRA layout over resolving a newer run.
    init_adapter = None
    if (
        checkpoint is not None
        and settings.resume_from is not None
        and (settings.init_adapter or settings.init_run)
        and (settings.resume_from / ADAPTER_DIR / "adapter_config.json").is_file()
    ):
        init_adapter = settings.resume_from / ADAPTER_DIR
    elif legacy_adapter is None:
        init_adapter = initial_adapter(settings)
    if init_adapter is not None:
        common["init_adapter"] = str(init_adapter)
    if not check:
        from ragdoll.finetune.exposure import write_training_data

        write_training_data(
            run_dir,
            config,
            sft_dir,
            common["dataset_version"],
            resume_step=len(previous_rows),
            previous=None
            if checkpoint is None
            else {key: checkpoint["identity"].get(key) for key in ("sft_dir", "dataset_version")},
            init_adapter=init_adapter,
        )
    if not check and settings.resume_from is None:
        common["cheetah"] = reset_training_database(settings.cheetah_port, run_dir)
        print(json.dumps({"cheetah": common["cheetah"]}), flush=True)
    if settings.mixed_batches:
        common["objectives"] = {
            split: dict(Counter(e.objective for e in examples))
            for split, examples in (("train", train), ("validation", validation))
        }
    model = load_base(base_dir, settings, device)
    model, targets = add_lora(model, settings, config.seed, legacy_adapter or init_adapter)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    common["lora"] = {"modules": len(targets), "first": targets[:8], "trainable": trainable}
    common["validation_examples"] = len(validation)
    common["parameters"] = total_params
    common["load_seconds"] = round(time.time() - started, 1)

    warmup = int(total_steps * settings.warmup_ratio)
    resume_step = len(previous_rows)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.parameters() if p.requires_grad],
                "initial_lr": settings.learning_rate,
            }
        ],
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    decay = None if checkpoint is None else checkpoint.get("lr_decay")
    if settings.resume_lr_decay is not None:
        start = schedule_factor(resume_step, total_steps, warmup, decay)
        if start <= 0:
            raise TrainError("train.resume_lr_decay: the schedule has already ended")
        decay = {"step": resume_step, "start": start, "power": settings.resume_lr_decay}
    if decay is not None:
        common["lr_decay"] = decay
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: schedule_factor(step, total_steps, warmup, decay),
        last_epoch=resume_step - 1,
    )
    model.train()
    keeper = None
    if settings.gradient_checkpointing and settings.keep_activations:
        keeper = Keeper.create(model, device, settings.gpu_reserve_gib)

    if check:
        longest = sorted(train, key=lambda e: e.tokens, reverse=True)[: 2 * accumulation]
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        timed = time.time()
        losses = [
            optimizer_step(
                model,
                longest[i : i + accumulation],
                optimizer,
                scheduler,
                settings,
                device,
                None,
                keeper,
            )
            for i in range(0, len(longest), accumulation)
        ]
        seconds = time.time() - timed
        ok = all(math.isfinite(loss) for loss in losses)
        tokens = sum(e.tokens for e in longest)
        per_token = seconds / tokens
        kept = None
        if keeper is not None:
            # The longest examples keep the least. Time an ordinary step both ways.
            batch = next(planned_batches(train, settings, config.seed))
            kept = {"longest": keeper.summary(), "batch_tokens": sum(e.tokens for e in batch)}
            keeper.kept = keeper.seen = 0
            for name, limit in (("seconds_recomputing", 0.0), ("seconds_keeping", keeper.share)):
                keeper.share = limit
                timed = time.time()
                optimizer_step(model, batch, optimizer, scheduler, settings, device, None, keeper)
                kept[name] = round(time.time() - timed, 2)
                if not limit:
                    keeper.kept = keeper.seen = 0
            kept["batch"] = keeper.summary()
            per_token = kept["seconds_keeping"] / kept["batch_tokens"]
        write_json(
            run_dir / CHECK_REPORT,
            {
                **common,
                "ok": ok,
                "check_losses": losses,
                "check_tokens": tokens,
                "check_seconds": round(seconds, 1),
                "peak_memory_bytes": peak_memory(device),
                "kept_activations": kept,
                "steps_planned": total_steps,
                "estimated_hours": round(per_token * common["mix"]["tokens"] / 3600, 2),
            },
        )
        return run_dir, ok

    examples_log = ExampleLog(run_dir, tokenizer, settings.transcript_every)
    if settings.transcript_every:
        print(f"example log: {run_dir / EXAMPLES_FILE}", flush=True)

    def measure_feedback(step: int, draw: int) -> dict[str, Any]:
        assert feedback is not None
        return feedback.measure(
            model,
            tokenizer,
            device,
            run_dir / "feedback",
            step,
            per_group=settings.feedback_per_group,
            strength=settings.feedback_strength,
            draw=draw,
        )

    initial: dict[str, Any] = {}
    if (settings.guarded_selection or feedback) and checkpoint is not None:
        initial = checkpoint["initial"]
        if feedback:
            feedback.apply(checkpoint["feedback_weights"])
    elif settings.evaluate_before:
        baseline, losses = validation_losses(
            model,
            validation,
            device,
            mixed=settings.mixed_batches,
            by_source=settings.batch_source is not None or feedback is not None,
            pass_tokens=settings.pass_tokens,
            seen=(seen := examples_log.watch()),
        )
        examples_log.validation(0, seen)
        if baseline is None or not math.isfinite(baseline):
            raise TrainError("evaluate_before requires a finite validation loss")
        initial["initial_validation_loss"] = baseline
        if losses:
            initial["initial_objective_losses"] = losses
        if feedback:
            initial["initial_feedback"] = measure_feedback(0, 0)
        if settings.guarded_selection:
            initial["initial_decisions"] = selection.decisions(
                model, tokenizer, device, validation, labels, answers := examples_log.watch()
            )
            examples_log.decisions(0, answers)
    if initial:
        common.update(initial)
        print(json.dumps(initial), flush=True)

    best_key = None
    best: float | None = None
    best_step = None
    best_weights = None
    # A feedback run already measured the same fixed validation decisions at
    # step zero. A first update that regresses must consume patience too.
    patience_best: float | None = (
        initial["initial_feedback"]["validation_errors"] if feedback else None
    )
    stale_checks = 0
    stop_reason = "step_limit"
    history = [
        {
            k: row[k]
            for k in (
                "step",
                "validation_loss",
                "objective_losses",
                "decisions",
                "selection_key",
                "feedback",
            )
            if k in row
        }
        for row in previous_rows
        if "validation_loss" in row
    ]
    if history:
        scored = [row for row in history if row["validation_loss"] is not None]
        rank_field = (
            "selection_key" if settings.guarded_selection or feedback else "validation_loss"
        )
        best_row = min(scored, key=lambda row: row[rank_field]) if scored else history[-1]
        best_key = best_row[rank_field]
        best_step, best = best_row["step"], best_row["validation_loss"]
        if settings.early_stopping_patience:
            stale_checks = previous_rows[history[-1]["step"] - 1]["checks_without_improvement"]
            if feedback:
                # All checks can be stale if none beat step zero.
                patience_best = min(patience_best, best_key[0])
            else:
                patience_best = history[-stale_checks - 1]["validation_loss"]
    if settings.feedback_keep_initial and (
        best_key is None or best_key[0] >= initial["initial_feedback"]["validation_errors"]
    ):
        # Reconstruct the same choice on resume, including interruptions before
        # the first check. The rolling checkpoint carries the selected tensors.
        best_step, best = 0, initial["initial_validation_loss"]
        best_key = [initial["initial_feedback"]["validation_errors"], best]
        if checkpoint is None:
            model.save_pretrained(str(run_dir / ADAPTER_DIR))
            if checkpoint_enabled:
                best_weights = adapter_weights(model)
    if legacy_adapter is not None:
        shutil.copytree(legacy_adapter, run_dir / ADAPTER_DIR)
        if checkpoint_enabled:
            best_weights = adapter_weights(model)
        common["resume"] = {"checkpoint_step": resume_step, "optimizer": "reinitialized"}
        print(f"Loaded saved adapter from step {resume_step}", flush=True)
    if settings.keep_adapters and settings.resume_from is not None:
        for path in sorted((settings.resume_from / KEPT_ADAPTERS_DIR).glob("step-*")):
            if (kept := kept_step(path)) is not None and kept <= resume_step:
                shutil.copytree(path, kept_adapter(run_dir, kept))
    if checkpoint is not None:
        best_weights = checkpoint["best_adapter"]
        if best_weights is not None:
            set_peft_model_state_dict(model, best_weights)
            model.save_pretrained(str(run_dir / ADAPTER_DIR))
        if settings.resume_new_data:
            losses = {}
            if best_weights is not None:
                best, losses = validation_losses(
                    model,
                    validation,
                    device,
                    mixed=settings.mixed_batches,
                    by_source=settings.batch_source is not None or feedback is not None,
                    pass_tokens=settings.pass_tokens,
                )
                if best is None or not math.isfinite(best):
                    raise TrainError("resume_new_data requires a finite validation loss")
                best_key = best
            previous_rows = rescored_rows(previous_rows, best_step, best, losses)
            history = [
                {k: row[k] for k in ("step", "validation_loss", "objective_losses") if k in row}
                for row in previous_rows
                if "validation_loss" in row
            ]
            print(json.dumps({"rescored_step": best_step, "validation_loss": best}), flush=True)
        set_peft_model_state_dict(model, checkpoint["adapter"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        torch.set_rng_state(checkpoint["rng"]["cpu"])
        if device != "cpu":
            getattr(torch, device).set_rng_state(checkpoint["rng"][device])
        common["resume"] = {"checkpoint_step": resume_step, "optimizer": "restored"}
        if settings.resume_new_data:
            common["resume"]["previous_data"] = {
                key: checkpoint["identity"][key] for key in sorted(new_data)
            }
        if settings.resume_learning_rate is not None:
            previous_rate = scheduler.get_last_lr()[0]
            reset_learning_rate(
                optimizer,
                scheduler,
                settings.resume_learning_rate,
                schedule_factor(resume_step, total_steps, warmup, decay),
            )
            common["resume"]["learning_rate"] = {
                "before": previous_rate,
                "after": settings.resume_learning_rate,
            }
        print(f"Restored training state at step {resume_step}", flush=True)
        del checkpoint

    step = resume_step
    if previous_rows and previous_rows[-1].get("stop_reason") == "validation_plateau":
        # A plateau ends the run for good; a time limit only ends that process.
        stop_reason = "validation_plateau"
    stream = planned_batches(train, settings, config.seed)
    batches = islice(stream, resume_step, total_steps)
    if stop_reason == "validation_plateau":
        batches = iter(())
    with ExitStack() as stack:
        if settings.checkpoint_eval is not None and stop_reason != "validation_plateau":
            from ragdoll.finetune.checkpoint_eval import scoring_worker

            stack.enter_context(
                scoring_worker(
                    settings.checkpoint_eval, run_dir, model.peft_config["default"], started
                )
            )
        log = stack.enter_context((run_dir / TRAIN_LOG).open("w", encoding="utf-8"))
        writer = stack.enter_context(CheckpointWriter(run_dir / CHECKPOINT))
        for row in previous_rows:
            log.write(json.dumps(row) + "\n")
        for step, batch in enumerate(batches, start=resume_step + 1):
            seen = examples_log.watch()
            loss = optimizer_step(
                model, batch, optimizer, scheduler, settings, device, seen, keeper
            )
            examples_log.training(step, seen)
            if not math.isfinite(loss):
                raise TrainError(f"non-finite training loss at step {step}")
            entry = {
                "step": step,
                "loss": round(loss, 5),
                "lr": scheduler.get_last_lr()[0],
                "elapsed_s": round(time.time() - started, 1),
            }
            out_of_time = (
                settings.max_hours is not None
                and time.time() - started >= settings.max_hours * 3600
                and step < total_steps
            )
            if (
                (settings.eval_every and step % settings.eval_every == 0)
                or step == total_steps
                or out_of_time
            ):
                validation_loss, losses = validation_losses(
                    model,
                    validation,
                    device,
                    mixed=settings.mixed_batches,
                    by_source=settings.batch_source is not None or feedback is not None,
                    pass_tokens=settings.pass_tokens,
                    seen=(seen := examples_log.watch()),
                )
                examples_log.validation(step, seen)
                if validation_loss is not None and not math.isfinite(validation_loss):
                    raise TrainError(f"non-finite validation loss at step {step}")
                entry["validation_loss"] = validation_loss
                measurement = {"step": step, "validation_loss": validation_loss}
                if losses:
                    entry["objective_losses"] = measurement["objective_losses"] = losses
                patience_score = validation_loss
                if feedback:
                    result = measure_feedback(step, len(history) + 1)
                    entry["feedback"] = measurement["feedback"] = result
                    patience_score = result["validation_errors"]
                    key = [patience_score, validation_loss]
                    entry["selection_key"] = measurement["selection_key"] = key
                elif settings.guarded_selection:
                    decisions = selection.decisions(
                        model,
                        tokenizer,
                        device,
                        validation,
                        labels,
                        answers := examples_log.watch(),
                    )
                    examples_log.decisions(step, answers)
                    key = selection.selection_key(initial, decisions, losses)
                    entry["decisions"] = measurement["decisions"] = decisions
                    entry["selection_key"] = measurement["selection_key"] = key
                else:
                    key = validation_loss
                history.append(measurement)
                if settings.keep_adapters:
                    model.save_pretrained(str(kept_adapter(run_dir, step)))
                if (
                    key is None
                    or best_key is None
                    or (key[0] < best_key[0] if best_step == 0 else key < best_key)
                ):
                    best_key = key
                    best, best_step = validation_loss, step
                    model.save_pretrained(str(run_dir / ADAPTER_DIR))
                    if checkpoint_enabled:
                        best_weights = adapter_weights(model)
                if settings.early_stopping_patience and validation_loss is not None:
                    if (
                        patience_best is None
                        or patience_best - patience_score > settings.early_stopping_min_delta
                    ):
                        patience_best, stale_checks = patience_score, 0
                    else:
                        stale_checks += 1
                    entry["checks_without_improvement"] = stale_checks
                    if (
                        stale_checks >= settings.early_stopping_patience
                        and min_stop_step <= step < total_steps
                    ):
                        stop_reason = "validation_plateau"
                        entry["stop_reason"] = stop_reason
            if out_of_time and stop_reason != "validation_plateau":
                stop_reason = "time_limit"
                entry["stop_reason"] = stop_reason
            log.write(json.dumps(entry) + "\n")
            log.flush()
            next_is_validation = step + 1 == total_steps or (
                settings.eval_every and (step + 1) % settings.eval_every == 0
            )
            now = monotonic()
            interval_due = checkpoint_interval and now >= next_checkpoint
            if checkpoint_enabled and (
                interval_due
                or (settings.checkpoint_every and step % settings.checkpoint_every == 0)
                or "validation_loss" in entry
                or next_is_validation
            ):
                os.fsync(log.fileno())
                writer.save(
                    {
                        "step": step,
                        "identity": identity,
                        "initial": initial,
                        "feedback_weights": feedback.weights if feedback else None,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "lr_decay": decay,
                    },
                    device,
                    ready={
                        "adapter": best_weights if step == best_step else adapter_weights(model),
                        "best_adapter": best_weights,
                    },
                )
                if interval_due:
                    next_checkpoint += (int((now - next_checkpoint) // checkpoint_interval) + 1) * (
                        checkpoint_interval
                    )
            print(json.dumps(entry), flush=True)
            if stop_reason in ("validation_plateau", "time_limit"):
                break
    if settings.guarded_selection:
        common["guard_passed"] = best_key[:2] == [0, 0]
    if feedback:
        common["validation_errors_reduced_by"] = (
            initial["initial_feedback"]["validation_errors"] - best_key[0]
        )
    model.save_pretrained(str(run_dir / LAST_ADAPTER_DIR))
    write_json(
        run_dir / TRAIN_REPORT,
        {
            **common,
            "ok": True,
            "steps": step,
            "steps_planned": total_steps,
            "stop_reason": stop_reason,
            "steps_per_epoch": steps_per_epoch,
            "min_stop_step": min_stop_step,
            "warmup_steps": warmup,
            "best_validation_loss": best,
            "best_step": best_step,
            "validation_history": history,
            "peak_memory_bytes": peak_memory(device),
            "kept_activations": keeper.summary() if keeper is not None else None,
            "seconds": round(time.time() - started, 1),
            "adapter": ADAPTER_DIR,
            "chat_template_file": str(sft_dir / "chat_template.jinja"),
        },
    )
    return run_dir, True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.finetune.train",
        description="LoRA fine-tuning of the base model on token-exact SFT data.",
    )
    parser.add_argument("config", type=Path)
    add_override_argument(parser)
    parser.add_argument(
        "--check", action="store_true", help="load, verify and time two steps; train nothing"
    )
    args = parser.parse_args(argv)
    # Transformers can look up optional kernels even when the checkpoint is local.
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    try:
        run_dir, ok = run(load_run_config(args.config, args.overrides), check=args.check)
    except (ConfigError, TrainError, GraphStoreError, OSError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report = run_dir / (CHECK_REPORT if args.check else TRAIN_REPORT)
    if not ok:
        failure = "training preflight failed" if args.check else "tokenizer parity failed"
        print(f"{failure}: see {report}", file=sys.stderr)
        return 1
    print(f"{'check' if args.check else 'training'} written to {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
