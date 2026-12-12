"""Does the model's confidence tell right answers from wrong ones?

    python -m ragdoll.finetune.confidence EVAL_RUN [--json OUT] [--threshold X ...]

Reads the ``predictions.jsonl`` of an evaluation run (``ragdoll.finetune.evaluate``;
``EVAL_RUN`` is the run directory or the file) whose predictions carry the
answer's token log-probabilities (``mean_logprob``, ``min_logprob``: runs made
since they were recorded). A prediction is *wrong* when its refusal was wrong
(``refusal_correct`` false) or its answer missed its keys (``answer_correct``
false); predictions with neither score are left out.

Per mode, for all predictions and separately for answers and refusals
(``refused``), and per signal (:data:`SIGNALS`):

    auroc       chance that a right prediction has a higher value than a wrong
                one (ties count half): 0.5 is no signal, 1.0 a perfect one
    thresholds  for each threshold: share of predictions below it (flagged),
                share of flagged ones that are wrong (precision) and share of
                wrong ones flagged (recall)

Measured on the ``agentic-1k-v3`` baseline (AGENTS.md), neither signal tells a
wrong answer from a right one unless the answer is a refusal, so the request
worklist (``python -m ragdoll.dataset.requests``) shows them but flags nothing
by them; run this report again on a fine-tuned model before relying on them.
Writes nothing unless ``--json``. Exit status: 0,
2 unreadable run or no log-probabilities.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

PREDICTIONS_FILE = "predictions.jsonl"
SIGNALS = ("min_logprob", "mean_logprob")
THRESHOLDS = (-0.01, -0.02, -0.03, -0.05, -0.1, -0.2, -0.5, -1.0, -2.0)
SUBSETS = ("all", "answers", "refusals")


class ConfidenceError(ValueError):
    """The predictions cannot be read or carry no log-probabilities."""


def read_predictions(path: Path) -> list[dict[str, Any]]:
    path = path / PREDICTIONS_FILE if path.is_dir() else path
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ConfidenceError(f"{path}: cannot read: {exc}") from exc
    predictions = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            predictions.append(json.loads(line))
        except ValueError as exc:
            raise ConfidenceError(f"{path}:{number}: invalid JSON: {exc}") from exc
    return predictions


def outcome(prediction: dict[str, Any]) -> bool | None:
    """Whether a prediction was right (``None``: nothing scored it)."""
    score = prediction.get("score") or {}
    if score.get("refusal_correct") is False or score.get("answer_correct") is False:
        return False
    if score.get("answer_correct") is True or score.get("refusal_correct") is True:
        return True
    return None


def auroc(right: Sequence[float], wrong: Sequence[float]) -> float | None:
    """Probability that a right value exceeds a wrong one (ties half); ``None`` if a side is empty."""
    if not right or not wrong:
        return None
    ordered = sorted([(v, 1) for v in right] + [(v, 0) for v in wrong])
    # Mann-Whitney U from average ranks (ties share their rank).
    rank_sum = 0.0
    i = 0
    while i < len(ordered):
        j = i
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        average = (i + j + 1) / 2  # ranks are 1-based
        rank_sum += average * sum(label for _, label in ordered[i:j])
        i = j
    u = rank_sum - len(right) * (len(right) + 1) / 2
    return round(u / (len(right) * len(wrong)), 4)


def threshold_rows(
    pairs: Sequence[tuple[float, bool]], thresholds: Iterable[float]
) -> list[dict[str, Any]]:
    """Flagged share, precision and recall of wrong predictions below each threshold."""
    wrong = sum(not ok for _, ok in pairs)
    rows = []
    for threshold in thresholds:
        flagged = [ok for value, ok in pairs if value < threshold]
        caught = sum(not ok for ok in flagged)
        rows.append(
            {
                "threshold": threshold,
                "flagged": round(len(flagged) / len(pairs), 4) if pairs else None,
                "precision": round(caught / len(flagged), 4) if flagged else None,
                "recall": round(caught / wrong, 4) if wrong else None,
            }
        )
    return rows


def _subset(prediction: dict[str, Any], subset: str) -> bool:
    refused = bool((prediction.get("score") or {}).get("refused"))
    return subset == "all" or (subset == "refusals") == refused


def analyze(
    predictions: Iterable[dict[str, Any]], thresholds: Sequence[float] = THRESHOLDS
) -> dict[str, Any]:
    """The report: per mode and subset, counts and per-signal AUROC and threshold rows."""
    scored = [
        (p, ok)
        for p in predictions
        if (ok := outcome(p)) is not None and all(p.get(s) is not None for s in SIGNALS)
    ]
    if not scored:
        raise ConfidenceError("no scored prediction carries token log-probabilities")
    report: dict[str, Any] = {}
    for mode in sorted({p["mode"] for p, _ in scored}):
        report[mode] = {}
        for subset in SUBSETS:
            rows = [(p, ok) for p, ok in scored if p["mode"] == mode and _subset(p, subset)]
            if not rows:
                continue
            cell: dict[str, Any] = {"n": len(rows), "wrong": sum(not ok for _, ok in rows)}
            for signal in SIGNALS:
                pairs = [(float(p[signal]), ok) for p, ok in rows]
                cell[signal] = {
                    "auroc": auroc([v for v, ok in pairs if ok], [v for v, ok in pairs if not ok]),
                    "thresholds": threshold_rows(pairs, thresholds),
                }
            report[mode][subset] = cell
    return report


def format_report(report: dict[str, Any]) -> str:
    lines = []
    for mode, subsets in report.items():
        for subset, cell in subsets.items():
            lines.append(f"{mode} / {subset}: n {cell['n']}, wrong {cell['wrong']}")
            for signal in SIGNALS:
                entry = cell[signal]
                lines.append(f"  {signal}: auroc {entry['auroc']}")
                for row in entry["thresholds"]:
                    lines.append(
                        f"    < {row['threshold']:>6}: flagged {row['flagged']}, "
                        f"precision {row['precision']}, recall {row['recall']}"
                    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ragdoll.finetune.confidence")
    parser.add_argument("run", type=Path, help="evaluation run directory or predictions.jsonl")
    parser.add_argument("--json", type=Path, help="also write the report here")
    parser.add_argument("--threshold", type=float, action="append", help="thresholds (repeatable)")
    args = parser.parse_args(argv)
    try:
        report = analyze(read_predictions(args.run), tuple(args.threshold or THRESHOLDS))
    except ConfidenceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_report(report))
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
