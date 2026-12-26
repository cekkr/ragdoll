"""Debug logs of what a model saw, replied and got wrong while it trains.

Two kinds of text end up in ``transcripts/`` of a training run, as Markdown:

- **Generated** replies (:class:`Transcript`): checkpoint scoring and evaluation
  write each question as soon as it is answered, with the context, every planning
  round (reasoning, queries, results, errors), the answer, the reference and the
  scores.
- **Teacher-forced** examples (:class:`ExampleLog`): the prompt of a training or
  validation step, its reference reply, the loss, and the reply tokens the model
  would have chosen differently. Each token is predicted after the *reference's*
  earlier tokens, so this is not an answer the model wrote. It costs no extra
  forward pass.

``examples.jsonl`` holds one line for every example of every optimizer step and
validation pass, without its prompt (``record`` and ``sft_step`` find it in the
SFT export). ``[train] transcript_every`` sets which optimizer steps also get a
readable transcript; 0 turns the example log off.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from ragdoll.context import ContextBundle
from ragdoll.engine.retrieval import Retrieval
from ragdoll.finetune.samples import block, reasoning_lines, render_prediction
from ragdoll.records import Record

if TYPE_CHECKING:
    from ragdoll.finetune.train import Example

EXAMPLES_FILE = "examples.jsonl"
TRANSCRIPTS_DIR = "transcripts"
#: Examples with the highest loss shown for each validation pass.
WORST_EXAMPLES = 16
#: Differing tokens listed per example; the count is always complete.
MAX_MISSES = 20
#: Reference tokens shown before a differing token.
LEAD_TOKENS = 8


@dataclass(frozen=True)
class Seen:
    """One example as a forward pass saw it."""

    example: Example
    #: Uniform mean cross-entropy of the completion tokens (nats per token).
    loss: float
    #: The most likely token at each completion position.
    predicted: list[int]


@dataclass(frozen=True)
class Decision:
    """An answer generated during guarded validation."""

    example: Example
    answer: str
    reference: str
    correct: bool
    score: dict[str, Any]


def transcript_path(run_dir: Path, kind: str, step: int) -> Path:
    return run_dir / TRANSCRIPTS_DIR / f"{kind}-step-{step:06d}.md"


def _identity(example: Example) -> dict[str, Any]:
    record, _, number = example.key.rpartition(":")
    return {
        "record": record,
        "sft_step": int(number) if number.isdigit() else None,
        "objective": example.objective or None,
    }


def _misses(seen: Seen) -> list[int]:
    pairs = zip(seen.example.completion_ids, seen.predicted, strict=True)
    return [i for i, (expected, predicted) in enumerate(pairs) if expected != predicted]


def example_row(seen: Seen, tokenizer: Any, phase: str, step: int) -> dict[str, Any]:
    """The ``examples.jsonl`` line of ``seen``."""
    ids, misses = seen.example.completion_ids, _misses(seen)
    return {
        "phase": phase,
        "step": step,
        **_identity(seen.example),
        "loss": round(seen.loss, 5),
        "prompt_tokens": len(seen.example.prompt_ids),
        "completion_tokens": len(ids),
        "wrong_tokens": len(misses),
        "target": tokenizer.decode(ids),
        "misses": [
            {
                "token": i,
                "expected": tokenizer.decode([ids[i]]),
                "predicted": tokenizer.decode([seen.predicted[i]]),
            }
            for i in misses[:MAX_MISSES]
        ],
    }


def _title(number: int, example: Example) -> list[str]:
    who = _identity(example)
    return [
        f"## {number}. {who['objective'] or 'step'} — `{who['record']}`, step {who['sft_step']}"
    ]


def _quote(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def render_seen(number: int, seen: Seen, tokenizer: Any) -> list[str]:
    ids, misses = seen.example.completion_ids, _misses(seen)
    target = tokenizer.decode(ids)
    lines = [
        *_title(number, seen.example),
        "",
        (
            f"Loss {seen.loss:.4f} per token. The model's first choice matches "
            f"{len(ids) - len(misses)} of {len(ids)} reference tokens."
        ),
        "",
        "**Prompt:**",
        "",
        *block(tokenizer.decode(seen.example.prompt_ids)),
        *reasoning_lines(tokenizer.decode(ids[:-1])),
        "**Reference reply:**",
        "",
        *block(target),
    ]
    if misses:
        lines += ["**Where the model would choose another token:**", ""]
        for i in misses[:MAX_MISSES]:
            lead = _quote(tokenizer.decode(ids[max(0, i - LEAD_TOKENS) : i]))
            expected = _quote(tokenizer.decode([ids[i]]))
            predicted = _quote(tokenizer.decode([seen.predicted[i]]))
            lines.append(f"- after {lead}: expected {expected}, predicted {predicted}")
        if len(misses) > MAX_MISSES:
            lines.append(f"- and {len(misses) - MAX_MISSES} more")
        lines.append("")
    return lines


def render_decision(number: int, decision: Decision, tokenizer: Any) -> list[str]:
    return [
        *_title(number, decision.example),
        "",
        "**Right.**" if decision.correct else "**Wrong.**",
        "",
        "**Prompt:**",
        "",
        *block(tokenizer.decode(decision.example.prompt_ids)),
        "**Model answer:**",
        "",
        *block(decision.answer),
        "**Reference answer:**",
        "",
        *block(decision.reference),
        f"Score: `{json.dumps(decision.score, sort_keys=True)}`",
        "",
    ]


class ExampleLog:
    """Writes ``examples.jsonl`` and the readable transcripts of a training run."""

    def __init__(self, run_dir: Path, tokenizer: Any, every: int) -> None:
        self.run_dir = run_dir
        self.tokenizer = tokenizer
        self.every = every

    def watch(self) -> list[Any] | None:
        """A list for the next pass to fill, or ``None`` when the log is off."""
        return [] if self.every else None

    def training(self, step: int, seen: Sequence[Seen] | None) -> None:
        """The batch of optimizer step ``step``, as the model was before that step."""
        if not seen:
            return
        self._append([example_row(s, self.tokenizer, "train", step) for s in seen])
        if step == 1 or step % self.every == 0:
            self._write(
                "learning",
                step,
                f"Learning prompts of optimizer step {step}",
                "The whole batch, measured before the step changed the weights.",
                [render_seen(n, s, self.tokenizer) for n, s in enumerate(seen, 1)],
            )

    def validation(self, step: int, seen: Sequence[Seen] | None) -> None:
        if not seen:
            return
        self._append([example_row(s, self.tokenizer, "validation", step) for s in seen])
        worst = sorted(seen, key=lambda s: s.loss, reverse=True)[:WORST_EXAMPLES]
        self._write(
            "validation",
            step,
            f"Validation loss after step {step}",
            f"The {len(worst)} examples with the highest loss, of {len(seen)}.",
            [render_seen(n, s, self.tokenizer) for n, s in enumerate(worst, 1)],
        )

    def decisions(self, step: int, answers: Sequence[Decision] | None) -> None:
        if not answers:
            return
        self._append(
            [
                {
                    "phase": "decision",
                    "step": step,
                    **_identity(d.example),
                    "answer": d.answer,
                    "reference": d.reference,
                    "correct": d.correct,
                    "score": d.score,
                }
                for d in answers
            ]
        )
        ordered = sorted(answers, key=lambda d: d.correct)
        wrong = sum(not d.correct for d in answers)
        self._write(
            "decisions",
            step,
            f"Generated validation answers after step {step}",
            f"{wrong} of {len(answers)} are wrong. They come first.",
            [render_decision(n, d, self.tokenizer) for n, d in enumerate(ordered, 1)],
        )

    def _append(self, rows: Sequence[dict[str, Any]]) -> None:
        with (self.run_dir / EXAMPLES_FILE).open("a", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _write(
        self, kind: str, step: int, title: str, note: str, sections: Sequence[list[str]]
    ) -> None:
        path = transcript_path(self.run_dir, kind, step)
        path.parent.mkdir(exist_ok=True)
        lines = [f"# {title}", "", note, ""]
        for section in sections:
            lines += section
        path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


class Transcript:
    """A Markdown file of generated answers that grows while the model works."""

    def __init__(self, path: Path, title: str, *, max_rounds: int) -> None:
        path.parent.mkdir(exist_ok=True)
        self.max_rounds = max_rounds
        self.count = 0
        self._out = path.open("w", encoding="utf-8")
        self._out.write(f"# {title}\n\n")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_error: object) -> None:
        self._out.close()

    def add(
        self,
        record: Record,
        prediction: dict[str, Any],
        retrieval: Retrieval | None,
        context: ContextBundle | None,
    ) -> None:
        self.count += 1
        lines = render_prediction(
            self.count, record, prediction, retrieval, context, max_rounds=self.max_rounds
        )
        self._out.write("\n".join(lines) + "\n")
        self._out.flush()


def progress(prediction: dict[str, Any]) -> str:
    """One line about a prediction, for a run's console log."""
    score = prediction["score"]
    checks = (score.get("answer_correct"), score.get("refusal_correct"))
    mark = "x" if False in checks else "ok" if True in checks else "-"
    parts = [f"  [{prediction['mode']}] {prediction['record_id']}: {mark}"]
    if "rounds" in prediction:
        rounds = prediction["rounds"]
        parts.append(f"{len(rounds)} rounds")
        parts.append(f"{sum(len(r['queries']) for r in rounds)} queries")
        errors = sum(len(r["errors"]) for r in rounds)
        if errors:
            parts.append(f"{errors} query errors")
    parts.append(f"{prediction.get('total_seconds', prediction['seconds']):.1f}s")
    return ", ".join(parts)
