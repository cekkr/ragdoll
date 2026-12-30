"""Score the latest rolling adapter on validation traces during training.

With ``[eval] pool`` each checkpoint gets the next random draw of ``limit``
traces from a fixed pool (:mod:`ragdoll.finetune.validation`); without it every
checkpoint is scored on the same ``limit`` traces.

While a checkpoint is scored, ``transcripts/checkpoint-step-<N>.md`` in the training
run shows each question step by step: context, planning rounds with reasoning,
queries and results, answer, reference and scores (:mod:`ragdoll.finetune.transcript`).

A ``[probe]`` section in the same config also asks every scored checkpoint
self-checking questions about what training had taught it by then
(:mod:`ragdoll.finetune.probe`).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragdoll import paths
from ragdoll.backends.gguf import GGUFModel
from ragdoll.config import (
    CheckpointEvalConfig,
    ConfigError,
    EvalConfig,
    RunConfig,
    add_override_argument,
    load_run_config,
)
from ragdoll.dataset_files import load_dataset, resolve_dataset
from ragdoll.finetune import evaluate, probe, validation
from ragdoll.finetune.metrics import intervals
from ragdoll.finetune.train import ADAPTER_DIR, CHECKPOINT, TRAIN_REPORT
from ragdoll.finetune.transcript import Transcript, progress, transcript_path
from ragdoll.records import Record
from ragdoll.runs import RUN_RECORD_FILE, create_run_dir, write_json

SCORES_FILE = "checkpoint_scores.jsonl"
SCORING_LOG = "checkpoint_scoring.log"
CHECKPOINT_PEFT_CONFIG = "checkpoint-adapter-config"
HIDDEN_GPU = {
    "CUDA_VISIBLE_DEVICES": "",
    "HIP_VISIBLE_DEVICES": "",
    "ROCR_VISIBLE_DEVICES": "",
}


def scoring_settings(config: RunConfig) -> EvalConfig:
    settings = config.eval
    if (
        settings is None
        or settings.split != "validation"
        or (settings.limit is None and settings.validation_panel is None)
        or not set(settings.modes) <= {"closed_book", "with_context", "planned"}
        or settings.execute_code
    ):
        raise ConfigError("checkpoint scoring needs a bounded validation generation config")
    return settings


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
    config_dir = train_run / CHECKPOINT_PEFT_CONFIG
    if not config_dir.is_dir():
        config_dir = train_run / ADAPTER_DIR
    shutil.copyfile(config_dir / "adapter_config.json", peft_dir / "adapter_config.json")
    save_file(state["adapter"], peft_dir / "adapter_model.safetensors")
    return state["step"], saved, peft_dir


def training_base(train_run: Path) -> Path:
    """The base model directory a training run used."""
    training = json.loads((train_run / RUN_RECORD_FILE).read_text())["config"]["train"]
    recorded = training["base_model_dir"]
    return Path(recorded) if recorded else paths.reference_model_dir()


def convert_adapter(peft_dir: Path, base: Path, gguf: Path) -> None:
    """Write a PEFT adapter as the llama.cpp adapter file ``GGUFModel(adapter_path=)`` takes."""
    subprocess.run(
        [
            sys.executable,
            str(paths.LLAMA_CPP_DIR / "convert_lora_to_gguf.py"),
            "--base",
            str(base),
            "--outtype",
            "f16",
            "--outfile",
            str(gguf),
            str(peft_dir),
        ],
        check=True,
        env={**os.environ, **HIDDEN_GPU},  # conversion runs on the CPU
    )


def score(
    config: RunConfig,
    train_run: Path,
    saved_after: int,
    *,
    scratch: Path | None,
    draw: int = 0,
) -> dict[str, Any] | None:
    """Generate gold-context and planned answers from a checkpoint adapter.

    ``draw`` is the number of this training run's earlier scorings; it selects
    the random draw when ``[eval] pool`` is set. With ``[probe]`` the same loaded
    model then answers probes, some of them taken from the scoring before.
    """
    settings = scoring_settings(config)
    dataset_dir = resolve_dataset(settings)
    manifest, records = load_dataset(dataset_dir, settings.split)
    drawn = None
    if settings.validation_panel is not None:
        sample, drawn = validation.fixed_panel(
            settings.validation_panel, dataset_dir, manifest, records
        )
    elif settings.pool is not None:
        sample, drawn = validation.sample(records, settings, config.seed, draw, key=train_run.name)
    else:
        assert settings.limit is not None
        sample = validation_sample(records, settings.limit, config.seed)
    if not sample:
        raise ConfigError("checkpoint scoring needs validation query traces")
    base = training_base(train_run)
    with tempfile.TemporaryDirectory(prefix="ragdoll-score-", dir=scratch) as root:
        work = Path(root)
        adapter = checkpoint_adapter(train_run, saved_after, work)
        if adapter is None:
            return None
        step, saved, peft_dir = adapter
        print(f"scoring checkpoint step {step}", flush=True)
        gguf = work / "adapter.gguf"
        convert_adapter(peft_dir, base, gguf)
        started = time.monotonic()
        predictions: list[dict[str, Any]] = []

        def keep(row: dict[str, Any]) -> None:
            predictions.append(row)
            print(progress(row), flush=True)

        written = transcript_path(train_run, "checkpoint", step)
        print(f"transcript: {written}", flush=True)
        with (
            GGUFModel(config.inference, seed=config.seed, adapter_path=gguf) as model,
            Transcript(
                written,
                f"Validation answers of checkpoint step {step}",
                max_rounds=config.planning.max_rounds,
            ) as transcript,
        ):
            plan = evaluate.trace_planner(
                model.chat,
                config.retrieval,
                config.planning,
                model.count_tokens,
                match_trace_format=settings.match_trace_format,
                legacy_max_rounds=settings.legacy_max_rounds,
            )
            metrics = evaluate.evaluate_records(
                sample,
                settings.modes,
                model.chat,
                plan=plan,
                strict_grounding=config.grounding.strict,
                on_prediction=keep,
                on_transcript=transcript.add,
            )
            device = model.placement.to_dict()
            seconds = round(time.monotonic() - started, 1)
            probed = None
            if config.probe is not None:
                probed = probe.probe_checkpoint(
                    config, train_run, step, model, previous_probes(train_run)
                )
        run_dir = create_run_dir(config)
        report = {
            "checkpoint_step": step,
            "checkpoint_mtime_ns": saved,
            "checkpoint_utc": datetime.fromtimestamp(saved / 1e9, UTC).isoformat(),
            "scored_utc": datetime.now(UTC).isoformat(),
            "seconds": seconds,
            "train_run": str(train_run),
            "base_model_dir": str(base),
            "device": device,
            "adapter_format": "f16-lora-on-reference-gguf",
            "match_trace_format": settings.match_trace_format,
            "legacy_max_rounds": settings.legacy_max_rounds,
            "dataset": {
                "dir": str(dataset_dir),
                "name": manifest.get("name"),
                "dataset_version": manifest.get("dataset_version"),
                "split": settings.split,
                "records": len(sample),
                "record_ids": [record.id for record in sample],
                **({"sample": drawn} if drawn is not None else {}),
            },
            "metrics": metrics,
            "intervals": intervals(metrics),
        }
        with (run_dir / evaluate.PREDICTIONS_FILE).open("w", encoding="utf-8") as out:
            for row in predictions:
                out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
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
                    "device",
                )
            },
            "metrics_dir": str(run_dir),
            "transcript": str(written),
            "sample": drawn,
            "intervals": report["intervals"],
            "metrics": {mode: groups["all"] for mode, groups in metrics.items()},
            **({"probes": probed} if probed is not None else {}),
        }


def previous_probes(train_run: Path) -> Path | None:
    """The probe run of this training's latest scoring that has one."""
    log = train_run / SCORES_FILE
    rows = [json.loads(row) for row in log.read_text().splitlines()] if log.is_file() else []
    runs = [row["probes"]["dir"] for row in rows if row.get("probes", {}).get("dir")]
    return Path(runs[-1]) if runs else None


def watch(
    config: RunConfig,
    train_run: Path,
    *,
    after: int,
    interval_seconds: int,
    first_due_ns: int | None = None,
    scratch: Path | None = None,
    state_file: Path | None = None,
) -> None:
    """Score the first new checkpoint, then the newest checkpoint at each deadline."""
    log_path = train_run / SCORES_FILE
    previous = log_path.read_text().splitlines() if log_path.is_file() else []
    interval = interval_seconds * 10**9
    deadline = first_due_ns
    draw = len(previous)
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
            entry = score(config, train_run, after, scratch=scratch, draw=draw)
            if entry is not None:
                draw += 1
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


@contextmanager
def scoring_worker(
    settings: CheckpointEvalConfig, train_run: Path, peft_config: Any, started: float
) -> Iterator[None]:
    """Run the opt-in scorer alongside the optimizer and reap it before export.

    The scorer runs on the CPU, unless its config sets ``[inference] gpu_when_free``:
    then every scoring checks the GPU and uses it only if training leaves room.
    """
    share_gpu = load_run_config(settings.config).inference.gpu_when_free
    overrides = [] if share_gpu else ["inference.n_gpu_layers=0"]
    config = load_run_config(settings.config, overrides)
    scoring = scoring_settings(config)
    dataset_dir = resolve_dataset(scoring)
    if scoring.validation_panel is not None:
        manifest, records = load_dataset(dataset_dir, scoring.split)
        validation.fixed_panel(scoring.validation_panel, dataset_dir, manifest, records)
    elif scoring.pool is not None:  # fail now, not at the first checkpoint
        validation.validation_pool(
            load_dataset(dataset_dir, scoring.split)[1], scoring.pool, config.seed
        )
    if not config.inference.resolved_gguf_path().is_file():
        raise ConfigError("checkpoint scoring requires a local reference GGUF")
    convert = paths.LLAMA_CPP_DIR / "convert_lora_to_gguf.py"
    if not convert.is_file():
        raise ConfigError(f"checkpoint scoring requires the llama.cpp converter at {convert}")
    peft_config.save_pretrained(train_run / CHECKPOINT_PEFT_CONFIG)
    interval = round(settings.every_hours * 3600)
    first_due = round((started + interval) * 10**9)
    env = {
        **os.environ,
        **({} if share_gpu else HIDDEN_GPU),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    log_path = train_run / SCORING_LOG
    with (
        tempfile.TemporaryDirectory(
            prefix="ragdoll-score-worker-", dir=settings.scratch_dir
        ) as scratch,
        log_path.open("w", encoding="utf-8") as log,
    ):
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "ragdoll.finetune.checkpoint_eval",
                str(settings.config),
                str(train_run),
                "--after-checkpoint-ns",
                "0",
                "--first-due-ns",
                str(first_due),
                "--interval-seconds",
                str(interval),
                "--scratch",
                scratch,
                *(part for override in overrides for part in ("--set", override)),
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        print(f"checkpoint scoring every {interval}s: {log_path}", flush=True)
        try:
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            elif process.returncode:
                print(
                    f"checkpoint scorer exited with {process.returncode}: {log_path}",
                    file=sys.stderr,
                )


def _stop_worker(*_args: object) -> None:
    raise SystemExit(0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("train_run", type=Path)
    parser.add_argument("--after-checkpoint-ns", type=int)
    parser.add_argument("--first-due-ns", type=int)
    parser.add_argument("--interval-seconds", type=int, default=5400)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--state-file", type=Path)
    add_override_argument(parser)
    args = parser.parse_args(argv)
    if args.interval_seconds <= 0:
        parser.error("--interval-seconds must be positive")
    config = load_run_config(args.config, args.overrides)
    settings = scoring_settings(config)
    dataset_dir = resolve_dataset(settings)
    config = dataclasses.replace(
        config, eval=dataclasses.replace(settings, dataset_dir=dataset_dir, dataset_run=None)
    )
    train_run = args.train_run.resolve()
    after = args.after_checkpoint_ns
    if after is None:
        checkpoint = train_run / CHECKPOINT
        after = checkpoint.stat().st_mtime_ns if checkpoint.is_file() else 0
    signal.signal(signal.SIGTERM, _stop_worker)
    watch(
        config,
        train_run,
        after=after,
        interval_seconds=args.interval_seconds,
        first_due_ns=args.first_due_ns,
        scratch=args.scratch,
        state_file=args.state_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
