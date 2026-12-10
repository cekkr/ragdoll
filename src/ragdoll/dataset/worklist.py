"""Worklist: which records of a dataset need work, and why.

    python -m ragdoll.dataset.worklist DATASET_DIR [--replay REPLAY_JSON]
        [--predictions PREDICTIONS_JSONL] [--out FILE] [--limit N]

Reads a dataset directory and, optionally, a replay report
(``ragdoll.finetune.traces``) and evaluation predictions
(``ragdoll.finetune.evaluate``), and writes one JSON line per record that
needs attention (to ``--out`` or standard output). It changes nothing: an
agent or a person reads the worklist, writes patches (``ragdoll.dataset.curate``
format) and runs the curation. Reasons:

``validation``     the record has validation issues (errors or warnings)
``replay``         its trace does not replay through the engine planner
``eval_failure``   a model got it wrong (``answer_correct`` false or a wrong refusal)
``template_text``  the question is still generator template text: a paraphrase
                   ``variant`` adds linguistic variety

``allowed_ops`` says what may be done: on the test split only ``edit`` and
``drop`` of real defects — never new records derived from how a model failed
there (that would tune the data to the evaluation).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ragdoll.dataset_files import DatasetError, load_manifest
from ragdoll.records import SPLITS, Record, iter_records, split_path

VALIDATION_FILE = "validation.json"
#: Generators whose questions are templates (``variant`` paraphrases help).
TEMPLATE_GENERATORS = ("ragdoll.dataset.synthetic", "ragdoll.dataset.worlds")


def worklist(
    dataset_dir: Path,
    *,
    replay: dict[str, Any] | None = None,
    predictions: list[dict[str, Any]] = (),  # type: ignore[assignment]
) -> Iterator[dict[str, Any]]:
    """Work items, record by record in split order."""
    load_manifest(dataset_dir)
    reasons: dict[str, list[dict[str, Any]]] = defaultdict(list)
    validation_path = dataset_dir / VALIDATION_FILE
    if validation_path.is_file():
        for issue in json.loads(validation_path.read_text()).get("issues", []):
            reasons[issue["record_id"]].append(
                {
                    "reason": "validation",
                    "severity": issue["severity"],
                    "code": issue["code"],
                    "message": issue["message"],
                }
            )
    for failure in (replay or {}).get("failures", []):
        reasons[failure["record"]].append({"reason": "replay", "problems": failure["problems"]})
    for row in predictions:
        score = row.get("score", {})
        wrong = score.get("answer_correct") is False or score.get("refusal_correct") is False
        if wrong:
            reasons[row["record_id"]].append(
                {"reason": "eval_failure", "mode": row.get("mode"), "answer": row.get("answer")}
            )
    for split in SPLITS:
        for record in iter_records(split_path(dataset_dir, split)):
            found = list(reasons.get(record.id, ()))
            if _template(record):
                found.append({"reason": "template_text"})
            if found:
                yield _item(record, found)


def _template(record: Record) -> bool:
    edited = any(e.get("op") in ("edit", "variant") for e in record.provenance.lineage)
    return record.provenance.generator in TEMPLATE_GENERATORS and not edited


def _item(record: Record, reasons: list[dict[str, Any]]) -> dict[str, Any]:
    if record.split == "test":
        ops = ["edit", "drop"]
    else:
        ops = ["edit", "variant", "drop", "add"]
    return {
        "record": record.id,
        "split": record.split,
        "group": record.group,
        "task_type": record.task_type,
        "pattern": record.trace.pattern if record.trace is not None else None,
        "question": record.question,
        "answer": record.answer,
        "reasons": reasons,
        "allowed_ops": ops,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.dataset.worklist",
        description="List the records of a dataset that need work.",
    )
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--replay", type=Path, help="replay.json from ragdoll.finetune.traces")
    parser.add_argument("--predictions", type=Path, help="predictions.jsonl from an evaluation")
    parser.add_argument("--out", type=Path, help="write here instead of standard output")
    parser.add_argument("--limit", type=int, help="at most N items")
    args = parser.parse_args(argv)
    try:
        replay = json.loads(args.replay.read_text()) if args.replay else None
        predictions = []
        if args.predictions:
            with args.predictions.open(encoding="utf-8") as handle:
                predictions = [json.loads(line) for line in handle if line.strip()]
        out = args.out.open("w", encoding="utf-8") if args.out else sys.stdout
        count = 0
        for item in worklist(args.dataset_dir, replay=replay, predictions=predictions):
            if args.limit is not None and count >= args.limit:
                break
            out.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
        if args.out:
            out.close()
            print(f"{count} work item(s) written to {args.out}", file=sys.stderr)
    except (OSError, json.JSONDecodeError, DatasetError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
