"""Compare two evaluation runs metric by metric (a baseline and a candidate model).

    python -m ragdoll.finetune.compare BASELINE_RUN CANDIDATE_RUN [--json OUT]
        [--gate] [--tolerance 0.02] [--gate-metric NAME ...]

Both arguments are ``ragdoll.finetune.evaluate`` run directories (or their
``metrics.json``). They are compared only if they scored the same dataset
version and split; otherwise the comparison is refused, because a difference
would mean nothing. For every mode and group (``all``, task types, trace
patterns) the table shows each metric of both runs and the difference, with
the number of records behind it. Higher is better except for
:data:`LOWER_IS_BETTER`; ``better`` / ``worse`` mark changes of at least
:data:`MIN_CHANGE`. Small groups move by whole records: read ``n``.

``--gate`` turns the comparison into a regression gate (a new model or dataset
version must not fall below the previous one on the test split): it fails when a
gated metric (:data:`GATE_METRICS`, or ``--gate-metric``) of a mode's ``all``
group is worse than the baseline by more than ``--tolerance`` (absolute, default
:data:`DEFAULT_TOLERANCE`: two records in a hundred), or when the candidate lacks
a mode or metric the baseline has. Per-group changes are not gated: small groups
move by whole records.

Exit status: 0 compared (and the gate passed), 1 the gate failed, 2 refused or
unreadable.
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
LOWER_IS_BETTER = frozenset(
    {"invalid_citations", "query_errors", "refused_wrongly", "parametric_leak"}
)
#: Metrics shown when present (in this order); the rest are counts and details.
SHOWN = (
    "answer_correct",
    "answer_equivalent",
    "paired_exact",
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
    "parametric_leak",
    "tests_passed",
    "code_correct",
    "code_entry_point",
    "pitfall_free",
)
MIN_CHANGE = 0.01
#: Metrics the regression gate checks by default (``all`` group of every mode).
GATE_METRICS = (
    "answer_correct",
    "refusal_correct",
    "citation_recall",
    "citation_precision",
    "invalid_citations",
    "plan_valid",
    "query_errors",
    "found_expected",
    "code_entry_point",
    "code_correct",
)
DEFAULT_TOLERANCE = 0.02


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
    drawn = [
        run["dataset"].get("sample", {}).get("records_sha256") for run in (baseline, candidate)
    ]
    if drawn[0] != drawn[1]:
        raise CompareError(
            "the runs scored different validation records; use the same eval.pool, eval.limit, "
            "eval.draw and seed for both"
        )
    if (
        "retrieved" in baseline["metrics"]
        and "retrieved" in candidate["metrics"]
        and baseline.get("trace_retrieval", False) != candidate.get("trace_retrieval", False)
    ):
        raise CompareError("retrieved mode uses different graph sources")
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


def gate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    metrics: tuple[str, ...] = GATE_METRICS,
    tolerance: float = DEFAULT_TOLERANCE,
) -> list[str]:
    """Regression-gate failures of ``candidate`` against ``baseline`` (empty: passed)."""
    if tolerance < 0:
        raise ValueError("tolerance must not be negative")
    failures = []
    rows = {
        (r["mode"], r["metric"]): r for r in compare(baseline, candidate) if r["group"] == "all"
    }
    for mode, groups in baseline["metrics"].items():
        values = groups.get("all", {})
        other = candidate["metrics"].get(mode, {}).get("all")
        if other is None:
            failures.append(f"{mode}: missing in the candidate")
            continue
        for metric in metrics:
            if values.get(metric) is None:
                continue
            row = rows.get((mode, metric))
            if row is None:
                failures.append(f"{mode} {metric}: missing in the candidate")
                continue
            sign = -1 if metric in LOWER_IS_BETTER else 1
            if sign * row["delta"] < -tolerance:
                failures.append(
                    f"{mode} {metric}: {row['baseline']:.3f} -> {row['candidate']:.3f} "
                    f"({row['delta']:+.3f}, tolerance {tolerance})"
                )
    return failures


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
    parser.add_argument(
        "--gate", action="store_true", help="exit 1 if a gated metric got worse (regression gate)"
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE,
        help=f"largest drop the gate accepts (absolute; default {DEFAULT_TOLERANCE})",
    )
    parser.add_argument(
        "--gate-metric",
        action="append",
        dest="gate_metrics",
        choices=SHOWN,
        help="metric the gate checks (repeatable; default: " + ", ".join(GATE_METRICS) + ")",
    )
    args = parser.parse_args(argv)
    try:
        baseline, base_model = load(args.baseline)
        candidate, new_model = load(args.candidate)
        rows = compare(baseline, candidate)
        failures = (
            gate(baseline, candidate, tuple(args.gate_metrics or GATE_METRICS), args.tolerance)
            if args.gate
            else []
        )
    except (CompareError, OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    dataset = baseline["dataset"]
    print(f"dataset {dataset.get('dataset_version')} split {dataset.get('split')}")
    print(f"baseline: {base_model}\ncandidate: {new_model}\n")
    print(format_rows(rows))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if args.gate:
        if failures:
            print("\ngate FAILED:\n" + "\n".join(f"  {f}" for f in failures))
            return 1
        print(f"\ngate passed (tolerance {args.tolerance})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
