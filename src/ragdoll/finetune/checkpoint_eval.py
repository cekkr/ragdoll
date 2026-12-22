"""Score the latest rolling adapter on a fixed validation sample during training."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragdoll import paths
from ragdoll.backends.gguf import GGUFModel
from ragdoll.config import ConfigError, RunConfig, add_override_argument, load_run_config
from ragdoll.dataset_files import load_dataset, resolve_dataset
from ragdoll.finetune import evaluate
from ragdoll.finetune.train import ADAPTER_DIR, CHECKPOINT, TRAIN_REPORT
from ragdoll.records import Record
from ragdoll.runs import RUN_RECORD_FILE, create_run_dir, write_json

SCORES_FILE = "checkpoint_scores.jsonl"


def validation_sample(records: list[Record], limit: int, seed: int) -> list[Record]:
    """Keep the same hash-selected traces, with up to a quarter refusal cases."""
    traces = sorted(
        (record for record in records if record.trace is not None),
        key=lambda record: hashlib.sha256(f"{seed}:{record.id}".encode()).digest(),
    )
    refusals = [record for record in traces if not record.answerable][: limit // 4]
    chosen = {record.id for record in refusals}
    return (
        refusals + [record for record in traces if record.id not in chosen][: limit - len(refusals)]
    )


def checkpoint_adapter(
    train_run: Path, saved_after: int, work: Path
) -> tuple[int, int, Path] | None:
    """Read the exact atomically published inode and export only its current adapter."""
    import torch
    from safetensors.torch import save_file

    with (train_run / CHECKPOINT).open("rb") as stream:
        saved = os.fstat(stream.fileno()).st_mtime_ns
        if saved <= saved_after:
            return None
        state = torch.load(stream, map_location="cpu", weights_only=True)
    peft_dir = work / "peft"
    peft_dir.mkdir()
    shutil.copyfile(
        train_run / ADAPTER_DIR / "adapter_config.json", peft_dir / "adapter_config.json"
    )
    save_file(state["adapter"], peft_dir / "adapter_model.safetensors")
    return state["step"], saved, peft_dir


def score(
    config: RunConfig,
    train_run: Path,
    saved_after: int,
    *,
    scratch: Path | None,
) -> dict[str, Any] | None:
    """Generate gold-context and planned answers from a checkpoint adapter."""
    settings = config.eval
    if (
        settings is None
        or settings.split != "validation"
        or settings.limit is None
        or not set(settings.modes) <= {"closed_book", "with_context", "planned"}
        or settings.execute_code
    ):
        raise ConfigError("checkpoint scoring needs a bounded validation generation config")
    dataset_dir = resolve_dataset(settings)
    manifest, records = load_dataset(dataset_dir, settings.split)
    sample = validation_sample(records, settings.limit, config.seed)
    if not sample:
        raise ConfigError("checkpoint scoring needs validation query traces")
    training = json.loads((train_run / RUN_RECORD_FILE).read_text())["config"]["train"]
    base = (
        Path(training["base_model_dir"])
        if training["base_model_dir"]
        else paths.reference_model_dir()
    )
    convert = paths.LLAMA_CPP_DIR / "convert_lora_to_gguf.py"
    with tempfile.TemporaryDirectory(prefix="ragdoll-score-", dir=scratch) as root:
        work = Path(root)
        adapter = checkpoint_adapter(train_run, saved_after, work)
        if adapter is None:
            return None
        step, saved, peft_dir = adapter
        print(f"scoring checkpoint step {step}", flush=True)
        gguf = work / "adapter.gguf"
        subprocess.run(
            [
                sys.executable,
                str(convert),
                "--base",
                str(base),
                "--outtype",
                "f16",
                "--outfile",
                str(gguf),
                str(peft_dir),
            ],
            check=True,
        )
        started = time.monotonic()
        with GGUFModel(config.inference, seed=config.seed, adapter_path=gguf) as model:
            plan = evaluate.trace_planner(
                model.chat, config.retrieval, config.planning, model.count_tokens
            )
            metrics = evaluate.evaluate_records(
                sample,
                settings.modes,
                model.chat,
                plan=plan,
                strict_grounding=config.grounding.strict,
            )
        run_dir = create_run_dir(config)
        report = {
            "checkpoint_step": step,
            "checkpoint_mtime_ns": saved,
            "checkpoint_utc": datetime.fromtimestamp(saved / 1e9, UTC).isoformat(),
            "scored_utc": datetime.now(UTC).isoformat(),
            "seconds": round(time.monotonic() - started, 1),
            "train_run": str(train_run),
            "base_model_dir": str(base),
            "adapter_format": "f16-lora-on-reference-gguf",
            "dataset": {
                "dir": str(dataset_dir),
                "name": manifest.get("name"),
                "dataset_version": manifest.get("dataset_version"),
                "split": settings.split,
                "records": len(sample),
                "record_ids": [record.id for record in sample],
            },
            "metrics": metrics,
        }
        write_json(run_dir / evaluate.METRICS_FILE, report)
        return {
            **{
                key: report[key]
                for key in (
                    "checkpoint_step",
                    "checkpoint_mtime_ns",
                    "checkpoint_utc",
                    "scored_utc",
                    "seconds",
                )
            },
            "metrics_dir": str(run_dir),
            "metrics": {mode: groups["all"] for mode, groups in metrics.items()},
        }


def watch(
    config: RunConfig,
    train_run: Path,
    *,
    after: int,
    interval_seconds: int,
    scratch: Path | None = None,
    state_file: Path | None = None,
) -> None:
    """Score the first new checkpoint, then the newest checkpoint at each deadline."""
    log_path = train_run / SCORES_FILE
    previous = log_path.read_text().splitlines() if log_path.is_file() else []
    interval = interval_seconds * 10**9
    deadline = None
    if previous:
        latest = json.loads(previous[-1])
        after = max(after, latest["checkpoint_mtime_ns"])
        deadline = latest["scheduled_ns"] + interval
    while not (train_run / TRAIN_REPORT).is_file():
        if state_file is not None and state_file.read_text().strip() != "training":
            return
        checkpoint = train_run / CHECKPOINT
        now = time.time_ns()
        if (
            (deadline is None or now >= deadline)
            and checkpoint.is_file()
            and checkpoint.stat().st_mtime_ns > after
        ):
            entry = score(config, train_run, after, scratch=scratch)
            if entry is not None:
                scheduled = entry["checkpoint_mtime_ns"] if deadline is None else deadline
                entry["scheduled_ns"] = scheduled
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(entry) + "\n")
                    log.flush()
                    os.fsync(log.fileno())
                print(json.dumps(entry), flush=True)
                after = entry["checkpoint_mtime_ns"]
                deadline = scheduled + interval
                if now >= deadline:
                    deadline += ((now - deadline) // interval + 1) * interval
                continue
        time.sleep(10)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("train_run", type=Path)
    parser.add_argument("--after-checkpoint-ns", type=int)
    parser.add_argument("--interval-seconds", type=int, default=5400)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--state-file", type=Path)
    add_override_argument(parser)
    args = parser.parse_args(argv)
    if args.interval_seconds <= 0:
        parser.error("--interval-seconds must be positive")
    config = load_run_config(args.config, args.overrides)
    train_run = args.train_run.resolve()
    after = args.after_checkpoint_ns
    if after is None:
        checkpoint = train_run / CHECKPOINT
        after = checkpoint.stat().st_mtime_ns if checkpoint.is_file() else 0
    watch(
        config,
        train_run,
        after=after,
        interval_seconds=args.interval_seconds,
        scratch=args.scratch,
        state_file=args.state_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
