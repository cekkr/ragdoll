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

When both runs hold their ``predictions.jsonl``, a second table pairs them question by
question: how many answers the candidate gained and lost per source, with a two-sided
sign test. Two models can score alike and still answer different questions. Notes name
what else differs between the runs: ragdoll commit, planning and retrieval settings.

Exit status: 0 compared (and the gate passed), 1 the gate failed, 2 refused or
unreadable.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from typing import Any

from ragdoll.records import record_source

METRICS_FILE = "metrics.json"
PREDICTIONS_FILE = "predictions.jsonl"
RUN_FILE = "run.json"
#: Metrics where a smaller value is the improvement.
LOWER_IS_BETTER = frozenset(
    {
        "invalid_citations",
        "query_errors",
        "repeated_queries",
        "refused_with_evidence",
        "refused_wrongly",
        "parametric_leak",
    }
)
#: Metrics shown when present (in this order); the rest are counts and details.
SHOWN = (
    "answer_correct",
    "answer_equivalent",
    "paired_exact",
    "refusal_correct",
    "refused_with_evidence",
    "citation_recall",
    "citation_precision",
    "invalid_citations",
    "first_action_correct",
    "plan_valid",
    "query_errors",
    "repeated_queries",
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
            "the runs scored different validation records; use the same eval.validation_panel "
            "or the same eval.pool, eval.limit, eval.draw and seed for both"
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


def sign_test(gained: int, lost: int) -> float:
    """Two-sided exact sign test: the chance of a split at least this uneven by luck."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(gained, lost) + 1))
    return min(1.0, 2 * tail / 2**n)


def paired(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]], *, grounded: bool = False
) -> list[dict[str, Any]]:
    """Gained and lost questions per mode, kind and source (``all`` first).

    ``answer`` rows count correct answers; ``refusal`` rows the questions without an answer
    to score, where refusing is what is asked. Only questions both runs scored count.
    """
    old = {(row["mode"], row["record_id"]): row["score"] for row in baseline}
    groups: dict[tuple[str, str, str], list[tuple[bool, bool]]] = defaultdict(list)
    for row in candidate:
        before, after = old.get((row["mode"], row["record_id"])), row["score"]
        if before is None:
            continue
        for kind, metric in (("answer", "answer_correct"), ("refusal", "refusal_correct")):
            if before.get(metric) is not None and after.get(metric) is not None:
                field = "grounded_correct" if grounded else metric
                if before.get(field) is None or after.get(field) is None:
                    continue
                pair = (bool(before[field]), bool(after[field]))
                for source in ("all", record_source(row["record_id"])):
                    groups[row["mode"], kind, source].append(pair)
                break
    rows = []
    for (mode, kind, source), pairs in sorted(
        groups.items(), key=lambda item: (item[0][:2], item[0][2] != "all", item[0][2])
    ):
        gained = sum(new and not was for was, new in pairs)
        lost = sum(was and not new for was, new in pairs)
        rows.append(
            {
                "mode": mode,
                "kind": kind,
                "source": source,
                "n": len(pairs),
                "baseline": sum(was for was, _ in pairs),
                "candidate": sum(new for _, new in pairs),
                "gained": gained,
                "lost": lost,
                "p": round(sign_test(gained, lost), 4),
            }
        )
    return rows


def format_paired(rows: list[dict[str, Any]]) -> str:
    lines = [
        f"{'mode':<13}{'kind':<9}{'source':<10}{'n':>5}{'base':>6}{'new':>6}{'gained':>8}"
        + f"{'lost':>6}{'p':>8}"
    ]
    for r in rows:
        lines.append(
            f"{r['mode']:<13}{r['kind']:<9}{r['source']:<10}{r['n']:>5}{r['baseline']:>6}"
            f"{r['candidate']:>6}{r['gained']:>8}{r['lost']:>6}{r['p']:>8.3f}"
        )
    return "\n".join(lines)


def read_predictions(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def check_pairs(metrics: dict[str, Any], answers: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """Require one prediction per scored question and mode, even for a limited run."""
    keys = {(row["mode"], row["record_id"]) for row in answers}
    if not keys or len(keys) != len(answers):
        raise CompareError("missing or duplicate predictions")
    counts = {mode: groups["all"]["n"] for mode, groups in metrics["metrics"].items()}
    if counts != dict(Counter(mode for mode, _ in keys)):
        raise CompareError("prediction counts differ from metrics")
    return keys


def run_notes(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[str]:
    """What differs between two ``run.json`` records besides the model.

    Planned scores depend on the planner too, so a baseline scored by other code or with
    other settings does not measure the model alone. Settings only one run knows are
    left out: they were added later.
    """
    notes = []
    code = [
        f"{str(git.get('commit'))[:7]}{' with local changes' if git.get('dirty') else ''}"
        if git.get("commit")
        else "unknown code"
        for git in (run.get("git") or {} for run in (baseline, candidate))
    ]
    if code[0] != code[1] or "unknown code" in code or "local changes" in code[0]:
        notes.append(f"ragdoll code may differ: {code[0]} vs {code[1]}")
    old_eval, new_eval = (run.get("config", {}).get("eval") or {} for run in (baseline, candidate))
    for key, default in (("match_trace_format", False), ("legacy_max_rounds", None)):
        old, new = old_eval.get(key, default), new_eval.get(key, default)
        if old != new:
            notes.append(f"eval.{key}: {old} vs {new}")
    for section in ("planning", "retrieval", "grounding"):
        old, new = (run.get("config", {}).get(section) or {} for run in (baseline, candidate))
        for key in sorted(old.keys() & new.keys()):
            if old[key] != new[key]:
                notes.append(f"{section}.{key}: {old[key]} vs {new[key]}")
    return notes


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
        "--require-pairs",
        action="store_true",
        help="require complete predictions on identical questions and modes",
    )
    parser.add_argument(
        "--baseline-model", type=Path, help="verify the recorded baseline path and size"
    )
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
        dirs = [p.parent if p.name == METRICS_FILE else p for p in (args.baseline, args.candidate)]
        answers = [read_predictions(d / PREDICTIONS_FILE) for d in dirs]
        if args.require_pairs and check_pairs(baseline, answers[0]) != check_pairs(
            candidate, answers[1]
        ):
            raise CompareError("runs scored different questions or modes")
        if args.baseline_model:
            model = read_json(dirs[0] / RUN_FILE).get("model") or {}
            if (
                not model.get("gguf_path")
                or Path(model["gguf_path"]).resolve() != args.baseline_model.resolve()
                or model.get("size_bytes") != args.baseline_model.stat().st_size
            ):
                raise CompareError("baseline model path or size differs from the requested GGUF")
        pairs = paired(answers[0], answers[1])
        notes = run_notes(*(read_json(d / RUN_FILE) for d in dirs))
    except (CompareError, OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    dataset = baseline["dataset"]
    print(f"dataset {dataset.get('dataset_version')} split {dataset.get('split')}")
    print(f"baseline: {base_model}\ncandidate: {new_model}\n")
    print(format_rows(rows))
    if pairs:
        print("\n" + format_paired(pairs))
    for note in notes:
        print(f"note: {note}")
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
