"""Choose a training run's checkpoint by its answers instead of its validation loss.

CLI: ``python -m ragdoll.finetune.checkpoint_choice CONFIG TRAIN_RUN [--step N ...]
[--grounded] [--include-initial]``

Validation loss has not predicted answers: runs with a lower loss answered fewer
test questions. A run trained with ``[train] keep_adapters`` keeps the adapter of
every validation. This command lets each of them answer the *same* validation
questions (``CONFIG``: a ``kind = "eval"`` config on the validation split, e.g.
``configs/checkpoint-choice.toml``) and reports, per step, the right answers and
refusals, and the questions gained and lost against the step with the lowest loss.
An older run still has its best and its last adapter to compare. Before
completion, only logged, numbered adapters are eligible. With --grounded,
rank by fully cited answers and correct refusals on scorable questions.

The step with the most right answers over all modes is chosen. If requested,
the warm start (step zero) wins ties. Other ties are broken by lower
validation loss. A small lead can be chance (read ``p``), and the chosen step's
score is optimistic, because it was picked for it. The choice therefore says which
adapter to export (``[export] step``), never that the model is better: that is
measured on the test split against the published model.

It writes ``runs/eval/<UTC>-<name>/`` with ``choice.json`` and one
``predictions-step-<N>.jsonl`` per step. Exit 0, or 2 for a bad config or run.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ragdoll.backends.gguf import BackendUnavailableError, GGUFModel, ModelLoadError
from ragdoll.config import ConfigError, RunConfig, add_override_argument, load_run_config
from ragdoll.dataset_files import DatasetError, load_dataset, resolve_dataset
from ragdoll.finetune import evaluate, validation
from ragdoll.finetune.checkpoint_eval import (
    convert_adapter,
    scoring_settings,
    training_base,
    validation_sample,
)
from ragdoll.finetune.compare import format_paired, paired
from ragdoll.finetune.confidence import outcome
from ragdoll.finetune.exposure import ExposureError, read_training_data
from ragdoll.finetune.metrics import intervals
from ragdoll.finetune.train import TRAIN_LOG, TRAIN_REPORT, kept_adapter, saved_adapters
from ragdoll.runs import create_run_dir, write_json

CHOICE_FILE = "choice.json"


class ChoiceError(ValueError):
    """The training run has nothing to choose from."""


def predictions_file(step: int) -> str:
    return f"predictions-step-{step:06d}.jsonl"


def validation_adapters(train_run: Path) -> tuple[dict[int, Path], dict[int, float | None]]:
    """Snapshot the validation steps without reading a moving adapter or optimizer."""
    report = train_run / TRAIN_REPORT
    log = train_run / TRAIN_LOG
    if report.is_file():
        data = json.loads(report.read_text(encoding="utf-8"))
        losses = {r["step"]: r.get("validation_loss") for r in data.get("validation_history", [])}
        if data.get("best_step") == 0:
            losses[0] = data.get("initial_validation_loss")
        return saved_adapters(train_run), losses
    if not log.is_file():
        raise ChoiceError(f"{train_run} is not a finished run and has no training log")
    adapters = {}
    losses = {}
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                break  # interrupted write
            row = json.loads(line)
            if "validation_loss" not in row:
                continue
            step = row["step"]
            path = kept_adapter(train_run, step)
            if (path / "adapter_config.json").is_file() and (
                path / "adapter_model.safetensors"
            ).is_file():
                adapters[step] = path
                losses[step] = row["validation_loss"]
    return adapters, losses


def right_answers(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Questions answered or refused as they should be, per mode."""
    return dict(Counter(row["mode"] for row in rows if outcome(row)))


def choose(candidates: Sequence[dict[str, Any]]) -> int:
    """Keep the starting weights on ties. Break other ties by loss and then step."""

    def rank(row: dict[str, Any]) -> tuple[int, float, int]:
        loss = row["validation_loss"]
        if row["step"] == 0:
            return -sum(row["right"].values()), -math.inf, 0
        return -sum(row["right"].values()), math.inf if loss is None else loss, row["step"]

    return min(candidates, key=rank)["step"]


def run(
    config: RunConfig,
    train_run: Path,
    *,
    steps: Sequence[int] = (),
    scratch: Path | None = None,
    grounded: bool = False,
    include_initial: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Score the saved adapters of ``train_run`` (only ``steps``, if given) and choose one."""
    settings = scoring_settings(config)
    if "closed_book" in settings.modes:
        # Without context the right reply is a refusal, which the answer key counts as wrong.
        raise ConfigError("checkpoint choice compares with_context and planned answers only")
    adapters, losses = validation_adapters(train_run)
    if unknown := sorted(set(steps) - adapters.keys()):
        raise ChoiceError(f"{train_run} has no adapter of step {unknown}, only {list(adapters)}")
    if steps:
        adapters = {
            step: path
            for step, path in adapters.items()
            if step in steps or (include_initial and step == 0)
        }
    if include_initial and 0 not in adapters:
        warm = read_training_data(train_run).get("warm_start")
        if not warm or not (Path(warm["adapter"]) / "adapter_config.json").is_file():
            raise ChoiceError("cannot locate the recorded warm-start adapter")
        adapters[0] = Path(warm["adapter"])
    include_initial = 0 in adapters
    if len(adapters) < 2:
        raise ChoiceError(
            f"{train_run} has {len(adapters)} adapter(s) to choose from: "
            "train with [train] keep_adapters = true"
        )
    dataset_dir = resolve_dataset(settings)
    manifest, records = load_dataset(dataset_dir, settings.split)
    drawn = None
    if settings.validation_panel is not None:
        sample, drawn = validation.fixed_panel(
            settings.validation_panel, dataset_dir, manifest, records
        )
    elif settings.pool is not None:
        sample, drawn = validation.sample(records, settings, config.seed, settings.draw or 0)
    else:
        assert settings.limit is not None
        sample = validation_sample(records, settings.limit, config.seed)
    if not sample:
        raise ConfigError("checkpoint choice needs validation query traces")
    base = training_base(train_run)
    run_dir = create_run_dir(config)
    answers: dict[int, list[dict[str, Any]]] = {}
    candidates = []
    for step, adapter in adapters.items():
        started = time.monotonic()
        rows: list[dict[str, Any]] = []
        with (
            tempfile.TemporaryDirectory(prefix="ragdoll-choice-", dir=scratch) as work,
            (run_dir / predictions_file(step)).open("w", encoding="utf-8") as out,
        ):
            gguf = Path(work) / "adapter.gguf"
            convert_adapter(adapter, base, gguf)

            def keep(row: dict[str, Any], rows: list = rows, out: Any = out) -> None:
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                out.flush()

            with GGUFModel(config.inference, seed=config.seed, adapter_path=gguf) as model:
                metrics = evaluate.evaluate_records(
                    sample,
                    settings.modes,
                    model.chat,
                    plan=evaluate.trace_planner(
                        model.chat,
                        config.retrieval,
                        config.planning,
                        model.count_tokens,
                        match_trace_format=settings.match_trace_format,
                        legacy_max_rounds=settings.legacy_max_rounds,
                    ),
                    strict_grounding=config.grounding.strict,
                    on_prediction=keep,
                )
                device = model.placement.to_dict()
        answers[step] = rows
        scored = (
            [row for row in rows if row["score"]["grounded_correct"] is not None]
            if grounded
            else rows
        )
        if not scored:
            raise ChoiceError("no scorable grounded answers in this sample")
        right_by_mode = (
            dict(Counter(row["mode"] for row in scored if row["score"]["grounded_correct"]))
            if grounded
            else right_answers(rows)
        )
        candidates.append(
            {
                "step": step,
                "adapter": str(adapter),
                "validation_loss": losses.get(step),
                "right": right_by_mode,
                "answers": len(scored),
                "raw_right": right_answers(rows),
                "predictions": len(rows),
                "metrics": {mode: groups["all"] for mode, groups in metrics.items()},
                "intervals": intervals(metrics),
                "device": device,
                "seconds": round(time.monotonic() - started, 1),
            }
        )
        right = sum(candidates[-1]["right"].values())
        print(f"step {step}: {right} of {len(scored)} right", flush=True)
    by_loss = min(
        (c for c in candidates if c["step"] != 0),
        key=lambda c: math.inf if c["validation_loss"] is None else c["validation_loss"],
    )["step"]
    for candidate in candidates:
        candidate["against_lowest_loss"] = paired(
            answers[by_loss], answers[candidate["step"]], grounded=grounded
        )
        if include_initial:
            candidate["against_initial"] = paired(
                answers[0], answers[candidate["step"]], grounded=grounded
            )
    report = {
        "train_run": str(train_run),
        "grounded": grounded,
        "include_initial": include_initial,
        "match_trace_format": settings.match_trace_format,
        "legacy_max_rounds": settings.legacy_max_rounds,
        "base_model_dir": str(base),
        "dataset": {
            "dir": str(dataset_dir),
            "dataset_version": manifest.get("dataset_version"),
            "split": settings.split,
            "record_ids": [record.id for record in sample],
            **({"sample": drawn} if drawn is not None else {}),
        },
        "chosen_step": choose(candidates),
        "lowest_loss_step": by_loss,
        "steps": candidates,
    }
    write_json(run_dir / CHOICE_FILE, report)
    return run_dir, report


def format_report(report: dict[str, Any]) -> str:
    modes = sorted({mode for row in report["steps"] for mode in row["metrics"]})
    lines = [f"{'step':>6}{'loss':>10}" + "".join(f"{mode:>14}" for mode in modes) + "   right"]
    if report.get("grounded"):
        lines.insert(0, "Ranking by grounded answers and correct refusals")
    for row in report["steps"]:
        loss = row["validation_loss"]
        marks = [
            name
            for name, key in (("chosen", "chosen_step"), ("lowest loss", "lowest_loss_step"))
            if report[key] == row["step"]
        ]
        if row["step"] == 0:
            marks.append("warm start")
        lines.append(
            f"{row['step']:>6}{'-' if loss is None else format(loss, '.5f'):>10}"
            + "".join(f"{row['right'].get(mode, 0):>14}" for mode in modes)
            + f"{sum(row['right'].values()):>8} of {row['answers']}"
            + (f"  ({', '.join(marks)})" if marks else "")
        )
    chosen, by_loss = report["chosen_step"], report["lowest_loss_step"]
    if chosen != by_loss:
        row = next(row for row in report["steps"] if row["step"] == chosen)
        lines += [
            "",
            f"step {chosen} against step {by_loss} (lowest loss):",
            format_paired([r for r in row["against_lowest_loss"] if r["source"] == "all"]),
        ]
    if report.get("include_initial") and chosen:
        row = next(row for row in report["steps"] if row["step"] == chosen)
        lines += [
            "",
            f"step {chosen} against the warm start:",
            format_paired([r for r in row["against_initial"] if r["source"] == "all"]),
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.finetune.checkpoint_choice",
        description="Choose a training run's checkpoint by its validation answers.",
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("train_run", type=Path)
    parser.add_argument("--step", type=int, action="append", default=[], help="only these steps")
    parser.add_argument("--grounded", action="store_true", help="require complete, valid citations")
    parser.add_argument("--include-initial", action="store_true", help="compare to the warm start")
    parser.add_argument("--scratch", type=Path, help="directory for the converted adapters")
    add_override_argument(parser)
    args = parser.parse_args(argv)
    try:
        config = load_run_config(args.config, args.overrides)
        train_run = args.train_run.resolve()
        run_dir, report = run(
            config,
            train_run,
            steps=args.step,
            scratch=args.scratch,
            grounded=args.grounded,
            include_initial=args.include_initial,
        )
    except (
        ConfigError,
        ChoiceError,
        ExposureError,
        DatasetError,
        ModelLoadError,
        BackendUnavailableError,
        OSError,
        ValueError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_report(report))
    print(f"\nwritten to {run_dir / CHOICE_FILE}")
    if report["chosen_step"] == 0:
        print("Keep the warm start. No saved step scored higher.")
    elif (train_run / TRAIN_REPORT).is_file():
        print(f"export it with --set export.step={report['chosen_step']}")
    else:
        print("Training is unfinished. Export requires a completed training report.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
