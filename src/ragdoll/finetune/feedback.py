"""Greedy step checks and bounded, train-only loss weights for graph traces."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any

from ragdoll.context import extract_citations
from ragdoll.dataset_files import load_dataset
from ragdoll.finetune.metrics import WITH_CONTEXT, is_refusal, score_answer
from ragdoll.finetune.selection import greedy_reply
from ragdoll.finetune.sft import step_source
from ragdoll.planning import LEGACY_PLANNING_FORMAT, PlanError, parse_plan
from ragdoll.records import Record
from ragdoll.runs import write_json

if TYPE_CHECKING:
    from ragdoll.finetune.train import Example

MAX_TOKENS = 192


def verdict(record: Record, objective: str, reference: str, reply: str) -> str:
    """Check actions, answer keys and evidence rather than matching prose."""
    if objective == "plan":
        guided = record.trace.planning_format != LEGACY_PLANNING_FORMAT
        expected = parse_plan(reference, guided=guided)
        try:
            actual = parse_plan(reply, guided=guided)
        except PlanError:
            return "invalid_plan"
        if expected.action != actual.action or expected.queries != actual.queries:
            return "wrong_action_or_query"
        if set(expected.discard) != set(actual.discard):
            return "wrong_discard"
        if expected.note and not actual.note:
            return "missing_note"
    elif objective == "refusal":
        if not is_refusal(reply):
            return "missed_refusal"
        if set(extract_citations(reply)) != set(extract_citations(reference)):
            return "wrong_citations"
    else:
        score = score_answer(record, reply, mode=WITH_CONTEXT)
        if score.refused:
            return "false_refusal"
        if score.answer_correct is False or score.parametric_leak:
            return "wrong_answer"
        if score.answer_correct is None and reply.strip() != reference.strip():
            return "reference_mismatch"
        # SFT replay verifies all required evidence was visible. A query can
        # return more than its declared minimum, so gold_context() alone can
        # flag a required citation as invisible. Precision rejects extra IDs.
        if score.citation_recall != 1 or score.citation_precision != 1:
            return "wrong_citations"
        if score.step_order is not None and score.step_order != 1:
            return "wrong_order"
    return "pass"


def update_weights(
    train: dict[str, dict[str, int]], previous: dict[str, float], strength: float
) -> dict[str, float]:
    """Shrink small samples towards uniform weighting and smooth between checks."""
    weights = {}
    for name, result in train.items():
        target = 1 + strength * result["errors"] / (result["n"] + 2)
        weights[name] = (previous.get(name, target) + target) / 2
    return weights


def train_hops(train: dict[str, dict[str, int]]) -> list[int]:
    """One extra turn for weak guided depths with at least two observed failures."""
    counts = defaultdict(int)
    errors = defaultdict(int)
    for name, result in train.items():
        if name.startswith("synth:guided/"):
            depth = int(name.rsplit("/", 1)[1])
            counts[depth] += result["n"]
            errors[depth] += result["errors"]
    extra = [h for h in sorted(counts) if errors[h] >= 2 and 3 * errors[h] >= counts[h]]
    return [1, 2, 3, 4, 5, *extra] if extra else []


class Feedback:
    """Pair a rotating training sample with a fixed, independent validation sample."""

    def __init__(
        self,
        report: dict[str, Any],
        train: list[Example],
        validation: list[Example],
        seed: int,
        *,
        validation_seed: int | None = None,
        passage_stages: bool = False,
    ):
        if not report.get("dataset_dir") or not report.get("dataset_version"):
            raise ValueError("feedback needs the dataset directory and version from SFT")
        self.groups: dict[str, dict[str, list[Example]]] = {}
        self.samples: dict[str, dict[str, list[Example]]] = {}
        self.records: dict[str, Record] = {}
        self.weights: dict[str, float] = {}
        seen_groups = set()
        for split, examples in (("train", train), ("validation", validation)):
            pinned = split == "validation" and validation_seed is not None
            draw_seed = validation_seed if pinned else seed
            manifest, records = load_dataset(Path(report["dataset_dir"]), split)
            if manifest.get("dataset_version") != report["dataset_version"]:
                raise ValueError("feedback dataset changed since SFT")
            if any(
                r.split != split or r.id in self.records or r.group in seen_groups for r in records
            ):
                raise ValueError("feedback dataset split or leakage group mismatch")
            seen_groups.update(r.group for r in records)
            self.records.update((r.id, r) for r in records)
            groups = defaultdict(list)
            for example in examples:
                record = self.record(example)
                if record.split != split:
                    raise ValueError(f"feedback split mismatch for {example.key}")
                if not record.trace or example.objective not in ("plan", "citation", "refusal"):
                    continue
                # Older SFT exports lack the guided suffix. Recover it from the trace.
                source = step_source(record) if example.source == "synth" else example.source
                name = f"{source}/{example.objective}"
                if source == "synth:guided":
                    hops = record.provenance.params.get("hops")
                    if type(hops) is not int or hops not in range(1, 6):
                        raise ValueError(f"missing guided depth for {example.key}")
                    name += f"/{hops}"
                if pinned and example.objective == "plan":
                    # Replay plans precede all answer/augmentation rows. Their
                    # original step numbers survive filtering during export.
                    index = int(example.key.rsplit(":", 1)[1])
                    if not 0 <= index < len(record.trace.rounds):
                        raise ValueError(f"unknown planning step for {example.key}")
                    name += f"/{record.trace.rounds[index].action}"
                if pinned and passage_stages and source == "musique":
                    # Separate the initial search from later lookups. A repaired
                    # trace can have several searches for one supporting passage.
                    name += f"/supports-{len(record.citations)}"
                    if example.objective == "plan" and record.trace.rounds[index].action == "query":
                        name += "/initial" if index == 0 else "/followup"
                groups[name].append(example)
            if not groups:
                raise ValueError(f"feedback needs labelled graph trace steps in {split}")
            self.groups[split] = dict(groups)
            self.samples[split] = {}
            for name, rows in sorted(groups.items()):
                eligible = [r for r in rows if len(r.completion_ids) <= MAX_TOKENS]
                if eligible:
                    eligible.sort(
                        key=lambda e: hashlib.sha256(f"{draw_seed}:{e.key}".encode()).digest()
                    )
                    self.samples[split][name] = eligible
            if not self.samples[split]:
                raise ValueError(f"no feedback targets fit the token limit in {split}")

    def record(self, example: Example) -> Record:
        key = example.key.rsplit(":", 1)[0]
        if key not in self.records:
            raise ValueError(f"unknown feedback record {key}")
        return self.records[key]

    def apply(self, weights: dict[str, float]) -> None:
        self.weights = weights
        for name, rows in self.groups["train"].items():
            for example in rows:
                example.loss_scale = weights.get(name, 1.0)

    def measure(
        self,
        model: Any,
        tokenizer: Any,
        device: str,
        directory: Path,
        step: int,
        *,
        per_group: int,
        strength: float,
        draw: int,
    ) -> dict[str, Any]:
        """Check exact SFT prompts without gradients, then update training weights."""
        import torch

        started = monotonic()
        stats = {}
        predictions = []
        model.eval()
        try:
            with torch.no_grad():
                for split, groups in self.samples.items():
                    stats[split] = {}
                    for name, rows in groups.items():
                        n = min(per_group, len(rows))
                        first = draw * n if split == "train" else 0
                        errors = 0
                        for i in range(first, first + n):
                            row = rows[i % len(rows)]
                            result = self.predict(model, tokenizer, device, row)
                            errors += result["result"] != "pass"
                            predictions.append({"split": split, "group": name, **result})
                        stats[split][name] = {"n": n, "errors": errors}
        finally:
            model.train()
        self.apply(update_weights(stats["train"], self.weights, strength))
        summary = {
            **stats,
            "weights": self.weights,
            "train_hops": train_hops(stats["train"]),
            "validation_errors": sum(s["errors"] for s in stats["validation"].values()),
            "validation_n": sum(s["n"] for s in stats["validation"].values()),
        }
        directory.mkdir(exist_ok=True)
        write_json(
            directory / f"step-{step:06}.json",
            {
                "step": step,
                "seconds": round(monotonic() - started, 2),
                **summary,
                "predictions": predictions,
            },
        )
        hops = summary["train_hops"]
        if hops:
            (directory / f"synth-{step:06}.txt").write_text(
                f"synth.train_hops={json.dumps(hops)}\n"
            )
        return summary

    def predict(self, model: Any, tokenizer: Any, device: str, row: Example) -> dict[str, str]:
        reply, finished = greedy_reply(model, tokenizer, device, row, MAX_TOKENS)
        target = tokenizer.decode(row.completion_ids[:-1], skip_special_tokens=True)
        result = (
            verdict(self.record(row), row.objective, target, reply) if finished else "truncated"
        )
        return {"key": row.key, "reply": reply, "reference": target, "result": result}
