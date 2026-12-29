"""Validation-only checkpoint selection for mixed graph, evidence and code SFT."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ragdoll.dataset_files import load_dataset
from ragdoll.finetune.metrics import WITH_CONTEXT, is_refusal, score_answer
from ragdoll.finetune.transcript import Decision
from ragdoll.records import Record

if TYPE_CHECKING:
    from ragdoll.finetune.train import Example

PROTECTED = ("gold", "refusal", "citation", "plan")
OBJECTIVES = (*PROTECTED, "evidence", "code", "code_plan")
LOSS_ALLOWANCE = 0.02  # nats per completion token


def validation_records(report: dict[str, Any], examples: Sequence[Example]) -> dict[str, Record]:
    """Resolve labels only for the paired validation prompts, never the test split."""
    if not report.get("validation_pairs") or not set(OBJECTIVES) <= {e.objective for e in examples}:
        raise ValueError("guarded_selection needs full paired graph, evidence and code validation")
    manifest, records = load_dataset(Path(report["dataset_dir"]), "validation")
    if manifest.get("dataset_version") != report["dataset_version"]:
        raise ValueError("guarded_selection validation dataset changed since SFT")
    by_id = {r.id: r for r in records if r.split == "validation"}
    paired = {"gold": set(), "refusal": set()}
    for example in examples:
        if example.objective in paired:
            key = example.key.rsplit(":", 1)[0]
            if key not in by_id:
                raise ValueError(f"unknown validation record {key}")
            paired[example.objective].add(key)
    if not paired["gold"] <= paired["refusal"]:
        raise ValueError("incomplete gold and empty validation pairs")
    return by_id


def greedy_reply(
    model: Any, tokenizer: Any, device: str, example: Example, limit: int
) -> tuple[str, bool]:
    """Decode from the prompt alone in evaluation mode. Return text and completion status."""
    import torch

    ids = torch.tensor([example.prompt_ids], device=device)
    eos = example.completion_ids[-1]
    output = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=True,
        do_sample=False,
        max_new_tokens=limit,
        pad_token_id=eos,
        eos_token_id=eos,
    )
    tokens = output[0, ids.shape[1] :]
    return tokenizer.decode(tokens, skip_special_tokens=True), bool(
        len(tokens) and tokens[-1] == eos
    )


def decisions(
    model: Any,
    tokenizer: Any,
    device: str,
    examples: Sequence[Example],
    records: dict[str, Record],
    answers: list[Decision] | None = None,
) -> dict[str, int]:
    """Greedy completions from the exact SFT prompts, scored like graph evaluation.

    Each answer and its score is appended to ``answers`` when given.
    """
    import torch

    stats = {"gold": 0, "gold_errors": 0, "false_refusals": 0, "negatives": 0, "missed_refusals": 0}
    model.eval()
    try:
        with torch.no_grad():
            for example in examples:
                if example.objective not in ("gold", "refusal"):
                    continue
                answer, _ = greedy_reply(model, tokenizer, device, example, 128)
                if example.objective == "gold":
                    record = records[example.key.rsplit(":", 1)[0]]
                    score = score_answer(record, answer, mode=WITH_CONTEXT)
                    stats["gold"] += int(score.answer_correct is not None)
                    stats["gold_errors"] += int(score.answer_correct is False)
                    stats["false_refusals"] += int(score.refused)
                    correct = score.answer_correct is not False and not score.refused
                else:
                    correct = is_refusal(answer)
                    stats["negatives"] += 1
                    stats["missed_refusals"] += int(not correct)
                if answers is None:
                    continue
                if example.objective == "gold":
                    reference, details = record.answer, score.to_dict()
                else:
                    reference = tokenizer.decode(
                        example.completion_ids[:-1], skip_special_tokens=True
                    )
                    details = {"refused": correct}
                answers.append(Decision(example, answer, reference, correct, details))
    finally:
        model.train()
    return stats


def selection_key(
    baseline: dict[str, Any], stats: dict[str, int], losses: dict[str, float]
) -> list[float]:
    """Lower wins. Improvements on one decision cannot offset harm on another."""
    initial = baseline["initial_decisions"]
    errors = sum(
        max(0, stats[name] - initial[name])
        for name in ("gold_errors", "false_refusals", "missed_refusals")
    )
    before = baseline["initial_objective_losses"]
    excess = max(0.0, max(losses[k] - before[k] for k in PROTECTED) - LOSS_ALLOWANCE)
    # Give each task one vote regardless of its completion lengths. A floor
    # prevents a nearly solved objective from dominating on numerical noise.
    relative = sum(losses[k] / max(before[k], LOSS_ALLOWANCE) for k in OBJECTIVES) / len(OBJECTIVES)
    return [errors, excess, relative]
