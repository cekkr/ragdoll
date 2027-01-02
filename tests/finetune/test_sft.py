from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import pytest

from ragdoll import paths
from ragdoll.config import RetrievalConfig, SftConfig, run_config_from_dict
from ragdoll.context import DO_NOT_KNOW, NOT_IN_CONTEXT, build_messages, cite
from ragdoll.dataset import build
from ragdoll.finetune import sft
from ragdoll.records import read_records, split_path

SAMPLE = paths.REPO_ROOT / "tests" / "data" / "musique-sample.jsonl"


class CharTokenizer:
    """One id per character, the end-of-turn text as one id: enough to check alignment."""

    eos_id = 1
    eos_token = "<|im_end|>"
    chat_template = "TEMPLATE"
    vocab_size = 0x110000

    def render_prompt(self, messages, *, enable_thinking):
        assert enable_thinking is False
        turns = "".join(f"<{m['role']}>{m['content']}{self.eos_token}" for m in messages)
        return turns + "<assistant>"

    def tokenize(self, text):
        ids = []
        for number, part in enumerate(text.split(self.eos_token)):
            if number:
                ids.append(self.eos_id)
            ids += [ord(c) + 2 for c in part]
        return ids

    def count_tokens(self, text):
        return len(self.tokenize(text))


def decode(ids):
    return "".join("<|im_end|>" if i == 1 else chr(i - 2) for i in ids)


def build_dataset(tmp_path, imports=True):
    dataset = {
        "allowed_licences": ["Apache-2.0", "CC-BY-SA-4.0"],
        "worlds": {"count": 2, "questions": 1},
    }
    if imports:
        dataset["imports"] = [{"format": "musique", "path": str(SAMPLE)}]
    config = run_config_from_dict({"name": "mix", "kind": "dataset", "seed": 1, "dataset": dataset})
    run_dir, ok = build.build(config)
    assert ok
    return run_dir


def sft_config(dataset_dir, **settings):
    return run_config_from_dict(
        {
            "name": "s",
            "kind": "finetune",
            "sft": {"dataset_dir": str(dataset_dir), **settings},
        }
    )


def test_steps_are_prompt_plus_completion_ending_with_eos(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    dataset_dir = build_dataset(tmp_path, imports=False)
    run_dir, complete = sft.run(sft_config(dataset_dir), tokenizer=CharTokenizer())
    assert complete
    report = json.loads((run_dir / sft.SFT_REPORT).read_text())
    assert (run_dir / sft.TEMPLATE_FILE).read_text() == "TEMPLATE"
    assert report["tokenizer"]["eos_id"] == 1 and report["left_out"] == []
    train = [json.loads(line) for line in (run_dir / sft.sft_file("train")).open()]
    records = {r.id: r for r in read_records(split_path(dataset_dir, "train"))}
    assert train and report["counts"]["train:steps"] == len(train)
    for line in train:
        assert line["completion_ids"][-1] == 1
        completion = decode(line["completion_ids"])
        prompt = decode(line["prompt_ids"])
        assert prompt.endswith("<assistant>") and "<system>" in prompt
        if line["kind"] == "answer":
            assert "action_index" not in line
            assert completion == records[line["record"]].answer + "<|im_end|>"
        else:
            assert completion.startswith('{"action": ')
            assert completion[line["action_index"] :].startswith(("answer", "query"))
    # the last step of each record is its answer; plan steps come first
    by_record = {}
    for line in train:
        by_record.setdefault(line["record"], []).append(line["kind"])
    assert all(kinds[-1] == "answer" for kinds in by_record.values())
    sample = report["parity_samples"][0]
    assert CharTokenizer().tokenize(sample["prompt"]) == sample["prompt_ids"]
    # The messages travel with the sample, so train can re-render them.
    rendered = CharTokenizer().render_prompt(sample["messages"], enable_thinking=False)
    assert rendered == sample["prompt"]


def test_template_differences_against_the_base_template():
    from ragdoll.finetune.train import template_differences

    class BaseTemplate:
        """Stand-in for a Hugging Face tokenizer: renders like CharTokenizer, or not."""

        def __init__(self, same):
            self.same = same

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
            assert tokenize is False and add_generation_prompt is True
            assert kwargs == {"enable_thinking": False}
            prompt = CharTokenizer().render_prompt(messages, enable_thinking=False)
            return prompt if self.same else prompt + " "

    messages = [{"role": "user", "content": "q"}]
    prompt = CharTokenizer().render_prompt(messages, enable_thinking=False)
    samples = [
        {"record": "r", "step": 0, "messages": messages, "prompt": prompt},
        {"record": "old", "step": 0, "prompt": prompt},  # written before messages were kept
    ]
    assert template_differences(BaseTemplate(True), samples) == {"compared": 1, "differ": []}
    assert template_differences(BaseTemplate(False), samples) == {
        "compared": 1,
        "differ": ["r step 0"],
    }


def test_long_steps_and_failed_replays_are_left_out(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    dataset_dir = build_dataset(tmp_path)
    run_dir, complete = sft.run(sft_config(dataset_dir, max_tokens=900), tokenizer=CharTokenizer())
    report = json.loads((run_dir / sft.SFT_REPORT).read_text())
    reasons = {entry["reason"] for entry in report["left_out"]}
    assert not complete and "length" in reasons
    assert report["lengths"]["max"] <= 900


def test_test_split_is_refused():
    import pytest

    from ragdoll.config import ConfigError

    with pytest.raises(ConfigError):
        SftConfig(dataset_run="x", splits=("train", "test"))


def test_retrieved_answers_require_evidence_and_training_split(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    dataset_dir = build_dataset(tmp_path, imports=False)
    train = read_records(split_path(dataset_dir, "train"))
    record = next(r for r in train if r.trace is not None and r.trace.pattern == "known")
    settings = RetrievalConfig(top_k=16, token_budget=4096)
    variant = sft.retrieved_answer(record, settings, CharTokenizer())
    assert variant is not None and variant["target"] == record.answer
    assert all(cite(item) in variant["messages"][-1]["content"] for item in record.citations)
    assert (
        sft.retrieved_answer(replace(record, split="validation"), settings, CharTokenizer()) is None
    )
    assert sft.retrieved_answer(record, replace(settings, token_budget=16), CharTokenizer()) is None


def test_deduplicate_train_keeps_distinct_targets_and_all_validation(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    dataset_dir = build_dataset(tmp_path, imports=False)
    train = read_records(split_path(dataset_dir, "train"))
    record = next(r for r in train if r.trace is not None and r.trace.pattern == "known")
    other = replace(record, id="alternative", answer=record.answer + " Confirmed.")
    valid = replace(record, split="validation")
    cfg = sft_config(dataset_dir, deduplicate_train=True)
    rows = []
    stats = sft.export_steps(
        [record, other, valid, valid],
        CharTokenizer(),
        cfg.retrieval,
        cfg.planning,
        cfg.sft,
        rows.append,
    )
    assert stats["counts"]["train:duplicates"] == 1
    assert [r["kind"] for r in rows if r["split"] == "train"] == ["plan", "answer", "answer"]
    assert stats["counts"]["validation:steps"] == 4


def test_gold_answers_add_only_distinct_train_prompts(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    dataset_dir = build_dataset(tmp_path, imports=False)
    records = read_records(split_path(dataset_dir, "train"))
    record = next(r for r in records if r.trace is not None and r.trace.pattern == "known")
    gold = sft.gold_answer(record)
    assert gold is not None and gold["messages"] == record.prompt_messages()
    assert sft.gold_answer(replace(record, split="validation")) is None

    run_dir, complete = sft.run(
        sft_config(dataset_dir, gold_answers=True, retrieved_answers=True),
        tokenizer=CharTokenizer(),
    )
    assert complete
    report = json.loads((run_dir / sft.SFT_REPORT).read_text())
    assert report["gold_answers"] is True
    assert report["counts"].get("validation:gold_answers", 0) == 0
    with (run_dir / sft.sft_file("train")).open() as stream:
        answers = [line for line in map(json.loads, stream) if line["kind"] == "answer"]
    assert len({(line["record"], tuple(line["prompt_ids"])) for line in answers}) == len(answers)


def test_empty_context_refusals_cover_a_hashed_share_of_train_questions(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    dataset_dir = build_dataset(tmp_path, imports=False)
    record = read_records(split_path(dataset_dir, "train"))[0]
    closed, empty = sft.empty_context_steps(record, 1.0)
    assert closed["messages"] == build_messages(record.question, None)
    assert closed["target"] == DO_NOT_KNOW
    assert "(no context)" in empty["messages"][-1]["content"]
    assert empty["target"] == NOT_IN_CONTEXT
    assert sft.empty_context_steps(record, 0.0) == []
    assert sft.empty_context_steps(replace(record, split="validation"), 1.0) == []

    run_dir, complete = sft.run(
        sft_config(dataset_dir, empty_context_share=0.5), tokenizer=CharTokenizer()
    )
    assert complete
    report = json.loads((run_dir / sft.SFT_REPORT).read_text())
    counts = report["counts"]
    assert report["empty_context_share"] == 0.5
    assert counts["train:refusal"] == counts["train:empty_context"] > 0
    assert counts.get("validation:refusal", 0) == 0
    with (run_dir / sft.sft_file("train")).open() as stream:
        refusals = [line for line in map(json.loads, stream) if line["kind"] == "refusal"]
    prompts = [tuple(line["prompt_ids"]) for line in refusals]
    assert len(set(prompts)) == len(prompts)


def test_empty_context_kinds_pick_the_refusals(monkeypatch, tmp_path):
    import pytest

    from ragdoll.config import ConfigError

    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    dataset_dir = build_dataset(tmp_path, imports=False)
    record = read_records(split_path(dataset_dir, "train"))[0]
    (closed,) = sft.empty_context_steps(record, 1.0, ("closed_book",))
    assert closed["target"] == DO_NOT_KNOW
    (empty,) = sft.empty_context_steps(record, 1.0, ("empty_retrieval",))
    assert empty["target"] == NOT_IN_CONTEXT
    with pytest.raises(ConfigError):
        SftConfig(dataset_run="x", empty_context_kinds=("open_book",))
    with pytest.raises(ConfigError):
        SftConfig(dataset_run="x", empty_context_kinds=())

    run_dir, _ = sft.run(
        sft_config(dataset_dir, empty_context_share=0.5, empty_context_kinds=["closed_book"]),
        tokenizer=CharTokenizer(),
    )
    report = json.loads((run_dir / sft.SFT_REPORT).read_text())
    assert report["empty_context_kinds"] == ["closed_book"]
    assert report["counts"]["train:refusal"] > 0


def test_unrelated_context_refusals_keep_only_facts_about_other_entities(monkeypatch, tmp_path):
    from ragdoll.context import extract_citations
    from ragdoll.knowledge import Fact

    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    dataset_dir = build_dataset(tmp_path, imports=False)
    records = read_records(split_path(dataset_dir, "train"))
    found = 0
    for record in records:
        bundle = sft.unrelated_context(record)
        if bundle is None:
            continue
        found += 1
        assert set(bundle.items) <= set(record.context.items)
        assert not set(bundle.items) & set(record.citations)
        gold = record.gold_context()
        cited_entities = {
            e
            for c in record.citations
            if c in gold.graph and isinstance(gold.graph.node(c), Fact)
            for e in (gold.graph.node(c).subject, gold.graph.node(c).object)
        } - {None}
        for item in bundle.items:
            fact = bundle.graph.node(item)
            assert not {fact.subject, fact.object} & cited_entities
        (step,) = sft.empty_context_steps(record, 1.0, ("unrelated_context",))
        assert step["target"] == NOT_IN_CONTEXT
        assert extract_citations(step["target"]) == []
        assert step["messages"] == build_messages(record.question, bundle)
    assert found > 0

    run_dir, _ = sft.run(
        sft_config(
            dataset_dir,
            empty_context_share=1.0,
            empty_context_kinds=["closed_book", "unrelated_context"],
        ),
        tokenizer=CharTokenizer(),
    )
    report = json.loads((run_dir / sft.SFT_REPORT).read_text())
    assert report["empty_context_kinds"] == ["closed_book", "unrelated_context"]
    with (run_dir / sft.sft_file("train")).open() as stream:
        refusals = [line for line in map(json.loads, stream) if line["kind"] == "refusal"]
    targets = Counter(decode(line["completion_ids"]).split("<")[0] for line in refusals)
    assert targets[DO_NOT_KNOW] > 0 and targets[NOT_IN_CONTEXT] > 0


def test_unrelated_context_skips_contexts_of_excerpts(tmp_path):
    dataset_dir = build_dataset(tmp_path, imports=True)
    musique = [r for r in read_records(split_path(dataset_dir, "train")) if r.id.startswith("mq.")]
    assert musique
    assert all(sft.unrelated_context(r) is None for r in musique)


def test_mixed_recipe_preserves_test_and_exports_each_objective(monkeypatch, tmp_path):
    from ragdoll.config import load_run_config
    from ragdoll.dataset.curate import curate

    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    configs = paths.REPO_ROOT / "configs"
    evidence, ok = build.build(load_run_config(configs / "contrast-dataset.toml"))
    assert ok
    config = load_run_config(configs / "mixed-dataset.toml")
    mixed, ok = curate(config)
    assert ok
    assert split_path(evidence, "test").read_bytes() == split_path(mixed, "test").read_bytes()
    settings = load_run_config(configs / "mixed-sft.toml")
    assert set(settings.sft.splits) == {"train", "validation"}
    for split, expected in (("train", 144), ("validation", 24)):
        graph_ids = {r.id for r in read_records(split_path(config.curate.expand.pool_dir, split))}
        records = read_records(split_path(mixed, split))
        traces = [r for r in records if r.trace is not None]
        assert len(traces) == expected
        assert {r.id for r in traces} <= graph_ids
        history = next(r for r in records if r.trace is None and r.answerable)
        trace = next(r for r in traces if r.answerable and r.citations and r.id.startswith("wd."))
        rows = []
        report = sft.export_steps(
            [history, trace],
            CharTokenizer(),
            settings.retrieval,
            settings.planning,
            replace(settings.sft, empty_context_share=1.0),
            rows.append,
        )
        assert not report["left_out"]
        objectives = {row["objective"] for row in rows}
        assert {"evidence", "citation", "plan"} <= objectives
        assert ("refusal" in objectives) == (split == "train")
        assert all(row["objective"] == "plan" for row in rows if row["kind"] == "plan")
        assert all(row["split"] == split for row in rows)
        assert report["sources"] == {split: dict(Counter(row["source"] for row in rows))}
        assert {row["source"] for row in rows if row["record"] == trace.id} == {"worlds"}
        assert sft.step_source(trace) == "worlds"
        guided = replace(trace, trace=replace(trace.trace, planning_format=2))
        assert sft.step_source(guided) == "worlds:guided"
        # Only the questions [curate.reasoning] added get a group of their own.
        params = {**trace.provenance.params, "mistake": "chain"}
        marked = replace(trace, provenance=replace(trace.provenance, params=params))
        assert sft.step_source(marked) == "worlds"
        assert sft.step_source(replace(marked, id="mq.x")) == "musique:reasoning"
        assert sft.step_source(replace(trace, id="mq.x")) == "musique"


def test_validation_pairs_are_exact_and_code_is_separate():
    from ragdoll.config import ImportConfig, load_run_config
    from ragdoll.dataset.importers import import_records
    from ragdoll.dataset.select import stratum

    config = load_run_config(paths.REPO_ROOT / "configs" / "guarded-sft.toml")
    trace = next(
        r
        for r in read_records(paths.REPO_ROOT / "datasets" / "agentic-1k-v3" / "validation.jsonl")
        if r.trace and r.answerable and r.id.startswith("wd.")
    )
    code, _ = import_records(
        ImportConfig(
            format="opc-sft",
            path=SAMPLE.with_name("opc-sft-sample.jsonl"),
            pitfalls=paths.REPO_ROOT / "examples" / "pitfalls" / "python-pitfalls.json",
        )
    )
    assert {stratum(r) for r in code} == {"code:pitfall", "code:plain"}
    tokenizer = CharTokenizer()
    for split in ("train", "validation"):
        rows = []
        report = sft.export_steps(
            [replace(trace, split=split), replace(code[0], split=split)],
            tokenizer,
            config.retrieval,
            config.planning,
            replace(config.sft, empty_context_share=1.0, max_tokens=30000),
            rows.append,
        )
        assert not report["left_out"]
        assert [r["objective"] for r in rows if r["record"] == code[0].id] == [
            "code_plan",
            "code_plan",
            "code",
        ]
        gold = [r for r in rows if r["objective"] == "gold"]
        if split == "train":
            assert not gold
            continue
        (positive,) = gold
        (negative,) = [r for r in rows if r["objective"] == "refusal"]
        assert decode(positive["prompt_ids"]) == tokenizer.render_prompt(
            trace.prompt_messages(), enable_thinking=False
        )
        assert sum(r["prompt_ids"] == positive["prompt_ids"] for r in rows) == 1
        assert decode(negative["prompt_ids"]) == tokenizer.render_prompt(
            build_messages(trace.question, sft.EMPTY_CONTEXT), enable_thinking=False
        )
        assert decode(negative["completion_ids"]) == NOT_IN_CONTEXT + tokenizer.eos_token


def test_fit_retrieved_answers_keeps_citations_and_replay(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    dataset_dir = build_dataset(tmp_path, imports=False)
    train = read_records(split_path(dataset_dir, "train"))
    record = next(r for r in train if r.trace is not None and r.trace.pattern == "known")
    cfg = sft_config(dataset_dir, retrieved_answers=True, fit_retrieved_answers=True)
    tokenizer = CharTokenizer()
    retrieval = RetrievalConfig(top_k=16, token_budget=4096)
    original = sft.retrieved_answer(record, retrieval, tokenizer)
    ids = sft.tokenize_step(original, tokenizer)
    limit = len(ids.prompt_ids) + len(ids.completion_ids) - 1
    fitted = sft.retrieved_answer(record, retrieval, tokenizer, max_tokens=limit)
    assert fitted["target"] == record.answer
    assert all(cite(item) in fitted["messages"][-1]["content"] for item in record.citations)
    assert len(sft.tokenize_step(fitted, tokenizer).prompt_ids) < len(ids.prompt_ids)
    assert (
        sft.retrieved_answer(
            replace(record, split="validation"), retrieval, tokenizer, max_tokens=limit
        )
        is None
    )

    def export(fit, budget):
        rows = []
        report = sft.export_steps(
            [record],
            tokenizer,
            retrieval,
            cfg.planning,
            replace(cfg.sft, max_tokens=budget, fit_retrieved_answers=fit),
            rows.append,
        )
        return report, rows

    before, base_rows = export(False, limit)
    after, fitted_rows = export(True, limit)
    # The original plan and answer are too long here too. Only the augmentation changes.
    assert before["left_out"][:-1] == after["left_out"]
    assert before["left_out"][-1]["step"] == after["fitted"][0]["step"] == 2
    assert fitted_rows[: len(base_rows)] == base_rows
    assert after["fitted"][0]["tokens"] <= limit
    assert fitted_rows[-1]["completion_ids"] == ids.completion_ids
    impossible, _ = export(True, 256)
    assert impossible["left_out"] and not impossible["fitted"]


def test_passage_answer_emphasizes_extraction_only_in_train(monkeypatch, tmp_path):
    from ragdoll.finetune.train import TrainError, load_sft

    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    base = build_dataset(tmp_path)
    records = {r.id: r for r in read_records(split_path(base, "train"))}
    run, _ = sft.run(sft_config(base, max_tokens=20000), tokenizer=CharTokenizer())
    _, splits = load_sft(run)
    marked = [e for e in splits["train"] if e.passage_answer_index is not None]
    assert marked
    for e in marked:
        r = records[e.key.rsplit(":", 1)[0]]
        text = decode(e.completion_ids[e.passage_answer_index :])
        assert text.startswith(f"{r.answer_keys[0]} {cite(r.citations[-1])}. The answer is ")
        ids = sft.tokenize_step({"messages": [], "target": r.answer}, CharTokenizer())
        assert (
            sft.passage_answer_index(replace(r, split="validation"), ids, CharTokenizer()) is None
        )
    assert all(e.passage_answer_index is None for e in splits.get("validation", []))

    # Aimed questions keep their own source name and the emphasis. Other sources are refused.
    path = run / "sft-train.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    row = next(r for r in rows if "passage_answer_index" in r)
    row["source"] = "musique:reasoning"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    _, splits = load_sft(run)
    assert any(e.source == row["source"] and e.passage_answer_index for e in splits["train"])
    row["source"] = "synth"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(TrainError, match="invalid passage_answer_index"):
        load_sft(run)


def test_lesson_review_pair_uses_inference_prompt_only_for_train(tmp_path):
    from ragdoll.config import PlanningConfig
    from ragdoll.context import build_lesson_review_messages
    from ragdoll.dataset.lessons import build_lessons

    path = tmp_path / "review.jsonl"
    wrong = "Restart from the first row."
    path.write_text(
        json.dumps(
            {
                "id": "batch",
                "split": "train",
                "reviewed": True,
                "source": "Review",
                "licence": "MIT",
                "topic": "batch recovery",
                "trigger": "Batch failed.",
                "mistake": "Restarting duplicates rows.",
                "fix": "Resume from the checkpoint.",
                "wrong_answer": wrong,
            }
        )
    )
    graph, records = build_lessons(path, guided=True)
    assert wrong not in json.dumps(graph.to_dict())
    primary = records[0]
    rows = []
    settings = SftConfig(dataset_dir=tmp_path, lesson_reviews=True)
    sft.export_steps(
        [*records, replace(primary, split="validation")],
        CharTokenizer(),
        RetrievalConfig(),
        PlanningConfig(),
        settings,
        rows.append,
    )
    assert {row["source"] for row in rows} == {"lessons:guided"}
    pair = [row for row in rows if row["objective"] == "lesson_review"]
    assert len(pair) == 2 and all(r["split"] == "train" for r in pair)
    for row, draft, target in zip(
        pair, [wrong, primary.answer], [primary.answer, "KEEP"], strict=True
    ):
        messages = build_lesson_review_messages(
            primary.question, primary.gold_context(), primary.citations[-1], draft
        )
        assert decode(row["prompt_ids"]) == CharTokenizer().render_prompt(
            messages, enable_thinking=False
        )
        assert decode(row["completion_ids"]) == target + CharTokenizer.eos_token
