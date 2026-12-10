"""Compare two evaluation runs metric by metric (a baseline and a candidate model).

    python -m ragdoll.finetune.compare BASELINE_RUN CANDIDATE_RUN [--json OUT]

Both arguments are ``ragdoll.finetune.evaluate`` run directories (or their
``metrics.json``). They are compared only if they scored the same dataset
version and split; otherwise the comparison is refused, because a difference
would mean nothing. For every mode and group (``all``, task types, trace
patterns) the table shows each metric of both runs and the difference, with
the number of records behind it. Higher is better except for
:data:`LOWER_IS_BETTER`; ``better`` / ``worse`` mark changes of at least
:data:`MIN_CHANGE`. Small groups move by whole records: read ``n``.
Exit status: 0 compared, 2 refused or unreadable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

METRICS_FILE = "metrics.json"
RUN_FILE = "run.json"
#: Metrics where a smaller value is the improvement.
LOWER_IS_BETTER = frozenset({"invalid_citations", "query_errors", "refused_wrongly"})
#: Metrics shown when present (in this order); the rest are counts and details.
SHOWN = (
    "answer_correct",
    "refusal_correct",
    "citation_recall",
    "citation_precision",
    "invalid_citations",
    "first_action_correct",
    "plan_valid",
    "query_errors",
    "found_expected",
    "context_recall",
    "extra_rounds",
    "step_recall",
    "step_order",
)
MIN_CHANGE = 0.01


class CompareError(ValueError):
    """The runs cannot be compared."""


def load(path: Path) -> tuple[dict[str, Any], str]:
    """``metrics.json`` of an eval run and the model file it used."""
    run_dir = path.parent if path.name == METRICS_FILE else path
    metrics = json.loads((run_dir / METRICS_FILE).read_text(encoding="utf-8"))
    model = "?"
    if (run_dir / RUN_FILE).is_file():
        record = json.loads((run_dir / RUN_FILE).read_text(encoding="utf-8"))
        model = (record.get("config", {}).get("inference", {}) or {}).get("gguf_path") or (
            record.get("model", {}).get("gguf_path") or "?"
        )
    return metrics, str(model)


def compare(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[dict[str, Any]]:
    """Rows (mode, group, metric, n, baseline, candidate, delta, verdict)."""
    for key in ("dataset_version", "split"):
        if baseline["dataset"].get(key) != candidate["dataset"].get(key):
            raise CompareError(
                f"different {key}: {baseline['dataset'].get(key)} vs "
                f"{candidate['dataset'].get(key)}"
            )
    rows = []
    for mode, groups in baseline["metrics"].items():
        other_groups = candidate["metrics"].get(mode)
        if other_groups is None:
            continue
        for group, values in groups.items():
            other = other_groups.get(group)
            if other is None:
                continue
            for metric in SHOWN:
                a, b = values.get(metric), other.get(metric)
                if a is None or b is None:
                    continue
                delta = b - a
                sign = -1 if metric in LOWER_IS_BETTER else 1
                verdict = ""
                if metric != "extra_rounds" and abs(delta) >= MIN_CHANGE:
                    verdict = "better" if sign * delta > 0 else "worse"
                rows.append(
                    {
                        "mode": mode,
                        "group": group,
                        "metric": metric,
                        "n": other.get(f"n_{metric}", other.get("n")),
                        "baseline": a,
                        "candidate": b,
                        "delta": round(delta, 4),
                        "verdict": verdict,
                    }
                )
    return rows


def format_rows(rows: list[dict[str, Any]]) -> str:
    lines = [f"{'mode':<13}{'group':<14}{'metric':<22}{'n':>5}{'base':>9}{'new':>9}{'delta':>9}"]
    for row in rows:
        lines.append(
            f"{row['mode']:<13}{row['group']:<14}{row['metric']:<22}{row['n'] or '':>5}"
            f"{row['baseline']:>9.3f}{row['candidate']:>9.3f}{row['delta']:>+9.3f}  {row['verdict']}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.finetune.compare",
        description="Compare the metrics of two evaluation runs on the same dataset split.",
    )
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--json", type=Path, help="also write the rows as JSON here")
    args = parser.parse_args(argv)
    try:
        baseline, base_model = load(args.baseline)
        candidate, new_model = load(args.candidate)
        rows = compare(baseline, candidate)
    except (CompareError, OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    dataset = baseline["dataset"]
    print(f"dataset {dataset.get('dataset_version')} split {dataset.get('split')}")
    print(f"baseline: {base_model}\ncandidate: {new_model}\n")
    print(format_rows(rows))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
