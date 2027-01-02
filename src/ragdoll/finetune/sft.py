"""Token-exact supervised fine-tuning data: what the model sees at inference, as token ids.

    python -m ragdoll.finetune.sft CONFIG     # kind = "finetune" with an [sft] section

Every record of the ``[sft]`` dataset splits is replayed through the engine
(:func:`ragdoll.finetune.traces.replay_record`, with the run's ``[retrieval]``
and ``[planning]`` settings and the model's own token counts), so each step's
messages are the engine's. Each step is then rendered with the chat template
embedded in ``[inference]``'s GGUF (thinking off, as the engine runs it) and
tokenized by llama.cpp:

``prompt_ids``      the rendered prompt, ending with the assistant turn;
``completion_ids``  the reference reply (canonical plan text or answer)
                    followed by the end-of-turn token: the only tokens with loss.

Training on these ids (``ragdoll.finetune.train``) means training sees exactly
the token sequence inference feeds and generates; the Hugging Face tokenizer of
the base model is only checked against them (``parity_samples`` in ``sft.json``:
messages, rendered prompt and completion, ids), never used to make training data. The chat template is saved as
``chat_template.jinja`` so the exported model carries the same template
(``ragdoll.finetune.export``).

Writes ``sft-<split>.jsonl`` (one step a line: ``record``, ``split``, ``step``,
``kind``, ``objective``, ``prompt_ids``, ``completion_ids``), ``sft.json`` (dataset version,
settings, tokenizer identity, counts, length statistics, left-out steps,
parity samples) and ``chat_template.jinja`` to ``runs/finetune/<UTC>-<name>/``.
With ``empty_context_share`` a hashed share of train questions also gets
``refusal`` steps (``empty_context_kinds``): closed book → ``I do not know.``,
an empty retrieval → the not-in-context sentence, and a context of only facts
about other entities (``unrelated_context``) → the not-in-context sentence with
no citation. A step longer than ``max_tokens`` or a trace that no longer replays is left
out and listed. Exit status: 0 every step written, 1 some left out (files are
still written), 2 config, dataset or model error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ragdoll.backends.gguf import BackendUnavailableError, GGUFModel, ModelLoadError
from ragdoll.config import (
    DEFAULT_EMPTY_CONTEXT_KINDS,
    EMPTY_CONTEXT_KINDS,
    ConfigError,
    PlanningConfig,
    RetrievalConfig,
    RunConfig,
    SftConfig,
    add_override_argument,
    config_to_dict,
    load_run_config,
)
from ragdoll.context import (
    DO_NOT_KNOW,
    LESSON_REVIEW_VERSION,
    NOT_IN_CONTEXT,
    PROMPT_FORMAT_VERSION,
    ContextBundle,
    build_lesson_review_messages,
    build_messages,
    cite,
    extract_citations,
)
from ragdoll.dataset_files import DatasetError, load_dataset, load_manifest, locate_dataset
from ragdoll.engine.retrieval import Retriever
from ragdoll.engine.words import memory_store
from ragdoll.finetune.metrics import key_found, normalize
from ragdoll.finetune.traces import replay_record
from ragdoll.grounding import item_texts
from ragdoll.knowledge import Fact, KnowledgeGraph
from ragdoll.planning import LEGACY_PLANNING_FORMAT
from ragdoll.records import REASONING_KINDS, Record, RecordError, record_source
from ragdoll.runs import create_run_dir, model_state, write_json

#: Layout of an ``sft-<split>.jsonl`` line and of ``sft.json``.
SFT_VERSION = 1
SFT_REPORT = "sft.json"
TEMPLATE_FILE = "chat_template.jinja"


def sft_file(split: str) -> str:
    return f"sft-{split}.jsonl"


class Tokenizer(Protocol):
    """What the exporter needs from a model: ``GGUFModel`` (vocab only) or a stand-in."""

    eos_id: int
    eos_token: str
    chat_template: str
    vocab_size: int

    def render_prompt(
        self, messages: Sequence[dict[str, str]], *, enable_thinking: bool
    ) -> str: ...

    def tokenize(self, text: str) -> list[int]: ...

    def count_tokens(self, text: str) -> int: ...


@dataclass
class StepIds:
    prompt: str
    completion: str
    prompt_ids: list[int]
    completion_ids: list[int]


def tokenize_step(step: dict[str, Any], tokenizer: Tokenizer) -> StepIds:
    """Prompt and completion ids of one replay step (completion ends with end-of-turn)."""
    prompt = tokenizer.render_prompt(step["messages"], enable_thinking=False)
    completion = step["target"] + tokenizer.eos_token
    prompt_ids = tokenizer.tokenize(prompt)
    completion_ids = tokenizer.tokenize(completion)
    if not completion_ids or completion_ids[-1] != tokenizer.eos_id:
        raise ValueError(f"completion does not end with the end-of-turn token: {completion!r}")
    return StepIds(prompt, completion, prompt_ids, completion_ids)


def plan_action_index(ids: StepIds, tokenizer: Tokenizer) -> int:
    """First differing completion token when only the canonical action is swapped."""
    alternate = ids.completion.replace('"action": "query"', '"action": "answer"', 1)
    if alternate == ids.completion:
        alternate = ids.completion.replace('"action": "answer"', '"action": "query"', 1)
    other = tokenizer.tokenize(alternate)
    for index, (left, right) in enumerate(zip(ids.completion_ids, other, strict=False)):
        if left != right:
            return index
    raise ValueError("tokenizer cannot distinguish the two plan actions")


def passage_answer_index(record: Record, ids: StepIds, tokenizer: Tokenizer) -> int | None:
    """Locate the cited extraction before the repeated closing answer in imported traces."""
    if (
        record.split != "train"
        or record.provenance.params.get("format") != "musique"
        or not record.trace
        or not record.citations
        or len(record.answer_keys) != 1
    ):
        return None
    key = record.answer_keys[0]
    last = record.citations[-1]
    marker = f" {key} {cite(last)}. The answer is {key}."
    if (
        not record.answer.endswith(marker)
        or key.casefold() not in record.trace.graph.node(last).text.casefold()
    ):
        return None
    # Compare complete tokenizations so a leading space merged into the key stays weighted.
    prefix = record.answer[: -len(marker)]
    replacement = "0" if key[0].isdigit() else "X"
    if key.startswith(replacement):
        replacement = "1" if replacement == "0" else "Y"
    alternate = tokenizer.tokenize(
        f"{prefix} {replacement} {cite(last)}. The answer is {key}." + tokenizer.eos_token
    )
    return next(
        (
            i
            for i, (a, b) in enumerate(zip(ids.completion_ids[:-1], alternate, strict=False))
            if a != b
        ),
        None,
    )


def retrieved_answer(
    record: Record,
    settings: RetrievalConfig,
    tokenizer: Tokenizer,
    *,
    max_tokens: int | None = None,
) -> dict[str, Any] | None:
    """An answer training step when the real retriever finds all its evidence."""
    if record.trace is None or record.split != "train" or not record.answerable:
        return None
    store = memory_store(record.trace.graph, settings)
    bundle = (
        Retriever(store, settings, count_tokens=tokenizer.count_tokens)
        .retrieve(record.question)
        .bundle
    )
    required = set(record.citations) | set(extract_citations(record.answer))
    if not required or not required <= bundle.citable_ids():
        return None
    step = {
        "kind": "answer",
        "messages": build_messages(record.question, bundle),
        "target": record.answer,
    }
    if max_tokens is None:
        return step
    # Keep whole items in retrieval order, including parents of cited procedure steps.
    for item in reversed(bundle.items):
        ids = tokenize_step(step, tokenizer)
        if len(ids.prompt_ids) + len(ids.completion_ids) <= max_tokens:
            break
        smaller = ContextBundle.from_graph(bundle.graph, (i for i in bundle.items if i != item))
        if required <= smaller.citable_ids():
            bundle = smaller
            step["messages"] = build_messages(record.question, bundle)
    return step


def gold_answer(record: Record) -> dict[str, Any] | None:
    """An answer training step with the trace's complete expected evidence."""
    if record.trace is None or record.split != "train":
        return None
    bundle = record.gold_context()
    required = set(record.citations) | set(extract_citations(record.answer))
    if bundle is None or not required <= bundle.citable_ids():
        return None
    return {
        "kind": "answer",
        "messages": build_messages(record.question, bundle),
        "target": record.answer,
    }


#: The context of an empty retrieval: renders as ``(no context)``.
EMPTY_CONTEXT = ContextBundle(KnowledgeGraph(id="empty", version="1"), ())


def unrelated_context(record: Record) -> ContextBundle | None:
    """The record's first-context facts that say nothing about its question.

    A fact is kept when it is neither cited nor expected by a trace round, none
    of its entities is an entity of such a fact or named in the question, and no
    answer key occurs in its text. ``None`` when no fact is left (chunk contexts,
    for instance, are never used: an excerpt can mention anything).
    """
    gold = record.gold_context()
    if record.context is None or gold is None:
        return None
    needed = set(record.citations)
    if record.trace is not None:
        for step in record.trace.rounds:
            needed.update(step.expect)
    question = normalize(record.question)
    related = {e.id for e in gold.graph.entities if normalize(e.name) in question}
    for node_id in needed:
        if node_id in gold.graph:
            node = gold.graph.node(node_id)
            if isinstance(node, Fact):
                related.update(e for e in (node.subject, node.object) if e is not None)
    first = record.context
    kept = []
    for item in first.items:
        node = first.graph.node(item)
        if not isinstance(node, Fact) or item in needed:
            continue
        if {node.subject, node.object} & related:
            continue
        text = normalize(" ".join(item_texts(first, [item])))
        if any(key_found(key, text) for key in record.answer_keys):
            continue
        kept.append(item)
    return ContextBundle.from_graph(first.graph, kept) if kept else None


def empty_context_steps(
    record: Record, share: float, kinds: Sequence[str] = DEFAULT_EMPTY_CONTEXT_KINDS
) -> list[dict[str, Any]]:
    """Refusals without evidence for a ``share`` of train records, picked by id hash.

    ``closed_book``: the question alone gets :data:`DO_NOT_KNOW`;
    ``empty_retrieval``: the question with an empty context gets
    :data:`NOT_IN_CONTEXT`; ``unrelated_context``: the question with only
    first-context facts about other entities (:func:`unrelated_context`; skipped
    when there are none) gets :data:`NOT_IN_CONTEXT`, citing nothing. They teach
    that an answer needs graph evidence, whatever the model remembers, and that
    a refusal does not cite facts unrelated to the question.
    """
    if record.split != "train" or share <= 0:
        return []
    if int(hashlib.sha256(record.id.encode()).hexdigest()[:8], 16) / 2**32 >= share:
        return []
    steps = {
        "closed_book": (build_messages(record.question, None), DO_NOT_KNOW),
        "empty_retrieval": (build_messages(record.question, EMPTY_CONTEXT), NOT_IN_CONTEXT),
    }
    if "unrelated_context" in kinds:
        unrelated = unrelated_context(record)
        if unrelated is not None:
            steps["unrelated_context"] = (
                build_messages(record.question, unrelated),
                NOT_IN_CONTEXT,
            )
    return [
        {"kind": "refusal", "messages": steps[kind][0], "target": steps[kind][1]}
        for kind in EMPTY_CONTEXT_KINDS
        if kind in kinds and kind in steps
    ]


def objective(record: Record, kind: str) -> str:
    """Classify a step before tokenization. Never infer the task from model text."""
    if record.trace is not None and record.trace.pattern == "code" and kind != "refusal":
        return "code_plan" if kind == "plan" else "code"
    if kind == "plan":
        return "plan"
    if kind == "refusal":
        return "refusal"
    if record.provenance.generator == "ragdoll.dataset.histories":
        return "evidence"
    if not record.answerable:
        return "refusal"
    return "citation" if record.citations else "answer"


def step_source(record: Record) -> str:
    """Source of a step's record, which ``[train] batch_source`` can reserve rows for.

    ``:guided`` marks traces in planning format 2, ``:reasoning`` the MuSiQue questions that
    ``[curate.reasoning]`` added.
    """
    guided = record.trace is not None and record.trace.planning_format > LEGACY_PLANNING_FORMAT
    source = record_source(record.id)
    if source == "musique" and record.provenance.params.get("mistake") in REASONING_KINDS:
        source += ":reasoning"
    return source + (":guided" if guided else "")


def _lesson_reviews(record: Record) -> list[tuple[dict[str, Any], str]]:
    """Use only the primary training view. A mistake description need not be a bad answer."""
    wrong = record.provenance.params.get("wrong_answer")
    if (
        record.split != "train"
        or record.provenance.generator != "ragdoll.dataset.lessons"
        or not isinstance(wrong, str)
        or not wrong.strip()
        or not record.answerable
        or record.trace is None
        or record.trace.pattern != "chain"
        or record.provenance.params.get("variant") != "correction"
    ):
        return []
    bundle = record.gold_context()
    if bundle is None or len(record.citations) != 2 or not record.citations[-1].endswith(".fix"):
        return []
    fix = record.citations[-1]
    return [
        (
            {
                "kind": "answer",
                "messages": build_lesson_review_messages(record.question, bundle, fix, draft),
                "target": target,
            },
            "lesson_reviews",
        )
        for draft, target in ((wrong, record.answer), (record.answer, "KEEP"))
    ]


def export_steps(
    records: Iterable[Record],
    tokenizer: Tokenizer,
    retrieval: RetrievalConfig,
    planning: PlanningConfig,
    settings: SftConfig,
    write: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    """Write every step of ``records`` with ``write``; return counts, lengths and left-outs."""
    counts: Counter[str] = Counter()
    sources: dict[str, Counter[str]] = {}
    lengths: list[int] = []
    completion_lengths: list[int] = []
    left_out: list[dict[str, Any]] = []
    fitted: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    refused: set[str] = set()
    seen: set[bytes] = set()
    for record in records:
        replay = replay_record(record, retrieval, planning, count_tokens=tokenizer.count_tokens)
        if not replay.ok:
            left_out.append({"record": record.id, "reason": "replay", "problems": replay.problems})
            counts["left_out_records"] += 1
            continue
        steps: list[tuple[dict[str, Any], str | None]] = [(step, None) for step in replay.steps]
        code = record.trace is not None and record.trace.pattern == "code"
        if settings.validation_pairs and record.split == "validation" and record.trace and not code:
            gold = {"kind": "answer", "messages": record.prompt_messages(), "target": record.answer}
            # Label identical replay prompts once. Preserve distinct planner contexts.
            steps = [(step, source) for step, source in steps if step != gold]
            steps.append((gold, "gold_validation"))
            if record.answerable:
                steps.append(
                    (
                        {
                            "kind": "refusal",
                            "messages": build_messages(record.question, EMPTY_CONTEXT),
                            "target": NOT_IN_CONTEXT,
                        },
                        "empty_validation",
                    )
                )
        if not code:
            alternatives = {
                "retrieved_answers": retrieved_answer(record, retrieval, tokenizer)
                if settings.retrieved_answers
                else None,
                "gold_answers": gold_answer(record) if settings.gold_answers else None,
            }
            for source, alternative in alternatives.items():
                if alternative is not None and all(alternative != step for step, _ in steps):
                    steps.append((alternative, source))
            if record.question not in refused:
                extra = empty_context_steps(
                    record, settings.empty_context_share, settings.empty_context_kinds
                )
                if extra:
                    refused.add(record.question)
                steps += [(step, "empty_context") for step in extra]
        if settings.lesson_reviews:
            steps += _lesson_reviews(record)
        for number, (step, source) in enumerate(steps):
            ids = tokenize_step(step, tokenizer)
            total = len(ids.prompt_ids) + len(ids.completion_ids)
            if (
                total > settings.max_tokens
                and source == "retrieved_answers"
                and settings.fit_retrieved_answers
            ):
                smaller = retrieved_answer(
                    record, retrieval, tokenizer, max_tokens=settings.max_tokens
                )
                if smaller is not None:
                    reduced = tokenize_step(smaller, tokenizer)
                    size = len(reduced.prompt_ids) + len(reduced.completion_ids)
                    if size <= settings.max_tokens:
                        duplicate = any(smaller == other for other, _ in steps)
                        fitted.append(
                            {
                                "record": record.id,
                                "step": number,
                                "original_tokens": total,
                                "tokens": size,
                                "duplicate": duplicate,
                            }
                        )
                        if duplicate:
                            continue
                        step, ids, total = smaller, reduced, size
            if total > settings.max_tokens:
                left_out.append(
                    {"record": record.id, "step": number, "reason": "length", "tokens": total}
                )
                counts["left_out_steps"] += 1
                continue
            if settings.deduplicate_train and record.split == "train":
                # Matched views often converge on the very same answer prompt.
                # Hash both sides, preserving different targets and the split boundary.
                pair = json.dumps([ids.prompt_ids, ids.completion_ids], separators=(",", ":"))
                digest = hashlib.sha256(pair.encode()).digest()
                if digest in seen:
                    counts["train:duplicates"] += 1
                    continue
                seen.add(digest)
            position = (
                passage_answer_index(record, ids, tokenizer) if step["kind"] == "answer" else None
            )
            write(
                {
                    **({"passage_answer_index": position} if position is not None else {}),
                    "version": SFT_VERSION,
                    "record": record.id,
                    "split": record.split,
                    "step": number,
                    "kind": step["kind"],
                    "objective": "lesson_review"
                    if source == "lesson_reviews"
                    else "gold"
                    if source == "gold_validation" and record.answerable
                    else objective(record, step["kind"]),
                    "source": step_source(record),
                    "prompt_ids": ids.prompt_ids,
                    "completion_ids": ids.completion_ids,
                    **(
                        {"action_index": plan_action_index(ids, tokenizer)}
                        if step["kind"] == "plan"
                        else {}
                    ),
                }
            )
            sources.setdefault(record.split, Counter())[step_source(record)] += 1
            counts[f"{record.split}:steps"] += 1
            counts[f"{record.split}:{step['kind']}"] += 1
            if source is not None:
                counts[f"{record.split}:{source}"] += 1
            counts[f"{record.split}:completion_tokens"] += len(ids.completion_ids)
            counts[f"{record.split}:tokens"] += total
            lengths.append(total)
            completion_lengths.append(len(ids.completion_ids))
            if len(samples) < settings.parity_samples and number in (0, len(steps) - 1):
                samples.append(
                    {
                        "record": record.id,
                        "step": number,
                        "messages": step["messages"],
                        "prompt": ids.prompt,
                        "completion": ids.completion,
                        "prompt_ids": ids.prompt_ids,
                        "completion_ids": ids.completion_ids,
                    }
                )
        counts["records"] += 1

    def stats(values: list[int]) -> dict[str, float]:
        if not values:
            return {}
        ordered = sorted(values)
        return {
            "max": ordered[-1],
            "mean": round(statistics.fmean(ordered), 1),
            "p50": ordered[len(ordered) // 2],
            "p95": ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))],
        }

    return {
        "counts": dict(sorted(counts.items())),
        "sources": {split: dict(sorted(found.items())) for split, found in sources.items()},
        "lengths": stats(lengths),
        "completion_lengths": stats(completion_lengths),
        "left_out": left_out,
        "fitted": fitted,
        "parity_samples": samples,
    }


def run(config: RunConfig, *, tokenizer: Tokenizer | None = None) -> tuple[Path, bool]:
    """Export the ``[sft]`` dataset; returns (run dir, nothing left out)."""
    if config.sft is None:
        raise ConfigError('sft export needs kind = "finetune" and an [sft] section')
    settings = config.sft
    dataset_dir = locate_dataset(settings.dataset_dir, settings.dataset_run)
    manifest = load_manifest(dataset_dir)
    records: list[Record] = []
    for split in settings.splits:
        records += load_dataset(dataset_dir, split)[1]

    model = None
    gguf_info: dict[str, Any] = {}
    if tokenizer is None:
        model = GGUFModel(config.inference, seed=config.seed, vocab_only=True)
        tokenizer = model
        gguf = config.inference.resolved_gguf_path()
        state = model_state(gguf)
        gguf_info = {
            "gguf_path": gguf.name,
            "repo_commit": state.get("repo_commit"),
            "size_bytes": state.get("size_bytes"),
            "architecture": model.architecture,
        }
    try:
        run_dir = create_run_dir(config)
        handles = {s: (run_dir / sft_file(s)).open("w", encoding="utf-8") for s in settings.splits}
        try:

            def write(line: dict[str, Any]) -> None:
                handles[line["split"]].write(json.dumps(line, separators=(",", ":")) + "\n")

            result = export_steps(
                records, tokenizer, config.retrieval, config.planning, settings, write
            )
        finally:
            for handle in handles.values():
                handle.close()
        template = tokenizer.chat_template
        (run_dir / TEMPLATE_FILE).write_text(template, encoding="utf-8")
        report = {
            "version": SFT_VERSION,
            "dataset_dir": str(dataset_dir),
            "dataset_version": manifest.get("dataset_version"),
            "dataset_name": manifest.get("name"),
            "splits": list(settings.splits),
            "max_tokens": settings.max_tokens,
            "retrieved_answers": settings.retrieved_answers,
            "fit_retrieved_answers": settings.fit_retrieved_answers,
            "deduplicate_train": settings.deduplicate_train,
            "lesson_reviews": settings.lesson_reviews,
            "gold_answers": settings.gold_answers,
            "validation_pairs": settings.validation_pairs,
            "empty_context_share": settings.empty_context_share,
            "empty_context_kinds": list(settings.empty_context_kinds),
            "retrieval": config_to_dict(config)["retrieval"],
            "planning": config_to_dict(config)["planning"],
            "formats": {
                "sft": SFT_VERSION,
                **({"lesson_review": LESSON_REVIEW_VERSION} if settings.lesson_reviews else {}),
                "context": manifest["formats"]["context"],
                "prompt": PROMPT_FORMAT_VERSION,
                "planning": manifest["formats"].get("planning", LEGACY_PLANNING_FORMAT),
            },
            "tokenizer": {
                "architecture": getattr(tokenizer, "architecture", None),
                **gguf_info,
                "eos_id": tokenizer.eos_id,
                "eos_token": tokenizer.eos_token,
                "vocab_size": tokenizer.vocab_size,
                "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
                "enable_thinking": False,
            },
            "files": {s: sft_file(s) for s in settings.splits},
            **result,
        }
        write_json(run_dir / SFT_REPORT, report)
    finally:
        if model is not None:
            model.close()
    return run_dir, not result["left_out"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.finetune.sft",
        description="Export token-exact training data (llama.cpp ids) from a dataset.",
    )
    parser.add_argument("config", type=Path)
    add_override_argument(parser)
    args = parser.parse_args(argv)
    try:
        run_dir, complete = run(load_run_config(args.config, args.overrides))
    except (
        ConfigError,
        DatasetError,
        RecordError,
        ModelLoadError,
        BackendUnavailableError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report = json.loads((run_dir / SFT_REPORT).read_text(encoding="utf-8"))
    print(json.dumps({"counts": report["counts"], "lengths": report["lengths"]}, indent=2))
    print(f"sft data written to {run_dir}")
    if not complete:
        print(f"{len(report['left_out'])} left out: see {run_dir / SFT_REPORT}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
