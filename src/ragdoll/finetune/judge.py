"""Grade the answers of an evaluation run with a judge model (LLM-as-judge).

    python -m ragdoll.finetune.judge CONFIG     # kind = "eval" with a [judge] section

``answer_correct`` in :mod:`ragdoll.finetune.metrics` is answer-key
containment: it misses paraphrased answers and accepts an answer that names
the key while saying something wrong. This module asks a model, for every
prediction of an evaluation run (``[judge] eval_dir`` / ``eval_run``), whether
the answer says what the reference answer says (``correct``) and whether every
claim is supported by the context the answering model was shown
(``faithful``). The judge is the ``[inference]`` GGUF — by default the
reference model, which then grades itself and its fine-tuned versions: a
stopgap until a stronger judge is chosen (ROADMAP, phase 1 open decision).
Judged numbers are therefore reported next to the key-based ones, never
instead of them, and the disagreements between the two are listed for a
person to read.

Contexts: ``with_context`` uses the record's gold context, ``planned`` the
items the run recorded (``context_items``) on the record's trace graph,
``retrieved`` none (the engine graph is not rebuilt here, so faithfulness is
not judged there), ``closed_book`` none.

The prompt (:data:`JUDGE_SYSTEM_PROMPT`, :func:`judge_messages`) is versioned
by :data:`JUDGE_PROMPT_VERSION` (2: citation ids are left out when there is no
context to check them against); the reply must be one JSON object
``{"correct": bool, "faithful": bool | null, "reason": str}``
(:func:`parse_verdict`). A reply that is not is recorded as ``unparsed`` and
counts in no rate.

Writes ``judgments.jsonl`` (one line per prediction: verdict, reason, the
key-based ``answer_correct``, ``disagrees``) and ``judge_metrics.json`` (per
mode and group: ``judge_correct``, ``judge_faithful``, ``agreement`` with
``answer_correct``, ``key_only`` / ``judge_only`` counts, ``unparsed``, and
``review``: up to ``review_sample`` disagreements in a fixed hash order) into
``runs/eval/<UTC>-<name>/``. Exit status: 0 done, 2 config, run, dataset or
model error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from ragdoll.backends.gguf import (
    BackendUnavailableError,
    Completion,
    GGUFModel,
    Message,
    ModelLoadError,
)
from ragdoll.config import (
    ConfigError,
    JudgeConfig,
    RunConfig,
    add_override_argument,
    load_run_config,
)
from ragdoll.context import ContextBundle, extract_citations, serialize_context
from ragdoll.dataset_files import DatasetError, load_dataset
from ragdoll.finetune.evaluate import METRICS_FILE, PREDICTIONS_FILE
from ragdoll.finetune.metrics import CLOSED_BOOK, PLANNED, WITH_CONTEXT
from ragdoll.records import Record, RecordError
from ragdoll.runs import create_run_dir, latest_run, write_json

JUDGMENTS_FILE = "judgments.jsonl"
JUDGE_METRICS_FILE = "judge_metrics.json"
#: Bump on any change to the judge prompt or verdict format.
JUDGE_PROMPT_VERSION = "2"

JUDGE_SYSTEM_PROMPT = (
    "You grade the answers of a question-answering system that must answer only from the "
    "context it is given and cite context ids in square brackets. Reply with one JSON object "
    'and nothing else: {"correct": true or false, "faithful": true, false or null, "reason": '
    '"one short sentence"}. "correct": the answer states what the reference answer states; '
    "wording may differ, extra correct detail is fine, a missing or wrong part makes it "
    "incorrect, and a refusal is correct only when the reference answer is a refusal. "
    '"faithful": every claim in the answer is supported by the context; null when there is '
    "no context. Judge only by the reference answer and the context, not by what you know."
)

ChatFn = Callable[[Sequence[Message]], Completion]


class JudgeError(ValueError):
    """An evaluation run cannot be judged."""


def without_citations(text: str) -> str:
    """``text`` without the ids it cites (brackets in code stay)."""
    for item in extract_citations(text):
        text = re.sub(rf"[ \t]*\[{re.escape(item)}\]", "", text)
    return text


def judge_messages(
    question: str, reference: str, answer: str, context: ContextBundle | None
) -> list[Message]:
    """The judge prompt for one answer.

    Without a context the judge cannot check a citation, so both texts are shown without
    theirs: it used to reject right answers for citing another passage than the reference.
    """
    parts = []
    if context is not None:
        parts.append(f"Context:\n{serialize_context(context)}")
    else:
        reference, answer = without_citations(reference), without_citations(answer)
    parts += [
        f"Question: {question}",
        f"Reference answer: {reference}",
        f"Answer to grade: {answer.strip() or '(empty)'}",
    ]
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_verdict(text: str, *, has_context: bool) -> dict[str, Any]:
    """``{"correct", "faithful", "reason"}`` from a judge reply; raises :class:`JudgeError`."""
    found = _OBJECT_RE.search(text)
    if found is None:
        raise JudgeError("no JSON object in the reply")
    try:
        data = json.loads(found.group(0))
    except json.JSONDecodeError as exc:
        raise JudgeError(f"invalid JSON: {exc.msg}") from exc
    if not isinstance(data, dict) or set(data) - {"correct", "faithful", "reason"}:
        raise JudgeError("the object must have only correct, faithful and reason")
    if not isinstance(data.get("correct"), bool):
        raise JudgeError("correct must be true or false")
    faithful = data.get("faithful")
    if faithful is not None and not isinstance(faithful, bool):
        raise JudgeError("faithful must be true, false or null")
    reason = data.get("reason", "")
    if not isinstance(reason, str):
        raise JudgeError("reason must be a string")
    return {
        "correct": data["correct"],
        "faithful": faithful if has_context else None,
        "reason": reason.strip(),
    }


def shown_context(record: Record, prediction: Mapping[str, Any]) -> ContextBundle | None:
    """The context the answering model was shown, when it can be rebuilt here."""
    mode = prediction["mode"]
    if mode == WITH_CONTEXT:
        return record.gold_context()
    if mode == PLANNED and record.trace is not None:
        items = prediction.get("context_items") or []
        if items and all(i in record.trace.graph for i in items):
            return ContextBundle.from_graph(record.trace.graph, items)
    return None


def judge_predictions(
    records: Mapping[str, Record],
    predictions: Sequence[Mapping[str, Any]],
    chat: ChatFn,
    on_judgment: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """One judgment per prediction (in order)."""
    judgments = []
    for prediction in predictions:
        record = records.get(prediction["record_id"])
        if record is None:
            raise JudgeError(f"prediction for unknown record {prediction['record_id']!r}")
        context = None if prediction["mode"] == CLOSED_BOOK else shown_context(record, prediction)
        messages = judge_messages(record.question, record.answer, prediction["answer"], context)
        completion = chat(messages)
        key_correct = prediction.get("score", {}).get("answer_correct")
        judgment: dict[str, Any] = {
            "record_id": record.id,
            "mode": prediction["mode"],
            "group": prediction.get("pattern") or record.report_group(),
            "context": context is not None,
            "answer_correct": key_correct,
            "reply": completion.text,
        }
        try:
            verdict = parse_verdict(completion.text, has_context=context is not None)
        except JudgeError as exc:
            judgment.update(correct=None, faithful=None, reason=None, error=str(exc))
        else:
            judgment.update(verdict)
        judgment["disagrees"] = (
            judgment["correct"] is not None
            and key_correct is not None
            and judgment["correct"] != key_correct
        )
        judgments.append(judgment)
        if on_judgment is not None:
            on_judgment(judgment)
    return judgments


def _rate(values: Sequence[bool | None]) -> float | None:
    known = [v for v in values if v is not None]
    return round(sum(known) / len(known), 4) if known else None


def summarize(judgments: Sequence[Mapping[str, Any]], review_sample: int) -> dict[str, Any]:
    """Per mode and group: judged rates, agreement with the key score, review sample."""
    cells: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for j in judgments:
        cells[j["mode"]][j["group"]].append(j)
        cells[j["mode"]]["all"].append(j)
    metrics: dict[str, Any] = {}
    for mode, groups in cells.items():
        metrics[mode] = {}
        for group in sorted(groups, key=lambda g: (g == "all", g)):
            rows = groups[group]
            both = [r for r in rows if r["correct"] is not None and r["answer_correct"] is not None]
            metrics[mode][group] = {
                "n": len(rows),
                "judge_correct": _rate([r["correct"] for r in rows]),
                "judge_faithful": _rate([r["faithful"] for r in rows]),
                "answer_correct": _rate([r["answer_correct"] for r in rows]),
                "agreement": _rate([r["correct"] == r["answer_correct"] for r in both]),
                "key_only": sum(1 for r in both if r["answer_correct"] and not r["correct"]),
                "judge_only": sum(1 for r in both if r["correct"] and not r["answer_correct"]),
                "unparsed": sum(1 for r in rows if r["correct"] is None),
            }
    disagreements = sorted(
        (j for j in judgments if j["disagrees"]),
        key=lambda j: hashlib.sha256(f"{j['mode']}:{j['record_id']}".encode()).hexdigest(),
    )
    review = [
        {k: j[k] for k in ("mode", "record_id", "answer_correct", "correct", "reason")}
        for j in disagreements[:review_sample]
    ]
    return {"metrics": metrics, "review": review}


def locate_eval(settings: JudgeConfig) -> Path:
    if settings.eval_dir is not None:
        return settings.eval_dir
    assert settings.eval_run is not None
    found = latest_run("eval", settings.eval_run)
    if found is None:
        raise JudgeError(f"no evaluation run named {settings.eval_run!r}")
    return found


def load_predictions(eval_dir: Path, settings: JudgeConfig) -> list[dict[str, Any]]:
    path = eval_dir / PREDICTIONS_FILE
    if not path.is_file():
        raise JudgeError(f"{eval_dir} has no {PREDICTIONS_FILE}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if settings.modes:
        rows = [r for r in rows if r["mode"] in settings.modes]
    if settings.limit is not None:
        taken: dict[str, int] = defaultdict(int)
        kept = []
        for row in rows:
            if taken[row["mode"]] < settings.limit:
                taken[row["mode"]] += 1
                kept.append(row)
        rows = kept
    if not rows:
        raise JudgeError(f"{path}: no predictions to judge")
    return rows


def run(config: RunConfig, *, chat: ChatFn | None = None) -> Path:
    """Judge an evaluation run as configured; ``chat`` overrides the judge model (tests)."""
    if config.judge is None:
        raise ConfigError('judging needs kind = "eval" and a [judge] section')
    settings = config.judge
    eval_dir = locate_eval(settings)
    try:
        evaluated = json.loads((eval_dir / METRICS_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise JudgeError(f"{eval_dir}: cannot read {METRICS_FILE}: {exc}") from exc
    dataset = evaluated["dataset"]
    _manifest, records = load_dataset(Path(dataset["dir"]), dataset["split"])
    predictions = load_predictions(eval_dir, settings)
    by_id = {r.id: r for r in records}

    with ExitStack() as stack:
        model_info: dict[str, Any] = {"gguf": None}
        if chat is None:
            model = stack.enter_context(GGUFModel(config.inference, seed=config.seed))
            chat = model.chat
            model_info["gguf"] = str(config.inference.resolved_gguf_path())
        run_dir = create_run_dir(config)
        print(f"judging {len(predictions)} predictions of {eval_dir.name}")
        with (run_dir / JUDGMENTS_FILE).open("w", encoding="utf-8") as out:

            def save(judgment: dict[str, Any]) -> None:
                out.write(json.dumps(judgment, ensure_ascii=False, sort_keys=True) + "\n")
                out.flush()

            judgments = judge_predictions(by_id, predictions, chat, on_judgment=save)
    summary = summarize(judgments, settings.review_sample)
    write_json(
        run_dir / JUDGE_METRICS_FILE,
        {
            "eval_dir": str(eval_dir),
            "dataset": dataset,
            "judge": model_info,
            "prompt_version": JUDGE_PROMPT_VERSION,
            **summary,
        },
    )
    print(format_summary(summary["metrics"]))
    print(f"{len(summary['review'])} disagreement(s) to review in {run_dir / JUDGE_METRICS_FILE}")
    return run_dir


def format_summary(metrics: Mapping[str, Any]) -> str:
    columns = ("n", "answer_correct", "judge_correct", "judge_faithful", "agreement", "unparsed")
    lines = [f"{'mode/group':<26}" + "".join(f"{c[:14]:>16}" for c in columns)]
    for mode, groups in metrics.items():
        for group, cell in groups.items():
            values = ["-" if cell[c] is None else cell[c] for c in columns]
            lines.append(f"{mode + '/' + group:<26}" + "".join(f"{v!s:>16}" for v in values))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.finetune.judge",
        description="Grade an evaluation run's answers with a judge model.",
    )
    parser.add_argument("config", type=Path)
    add_override_argument(parser)
    args = parser.parse_args(argv)
    try:
        run(load_run_config(args.config, args.overrides))
    except (
        ConfigError,
        JudgeError,
        DatasetError,
        RecordError,
        ModelLoadError,
        BackendUnavailableError,
        KeyError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
