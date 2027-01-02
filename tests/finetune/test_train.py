"""Training and merging on a tiny random model of the reference architecture (no download).

Skipped unless torch, transformers (with qwen3_5) and peft are installed (the ``ml`` extra).
"""

from __future__ import annotations

import itertools
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
    pytest.skip("transformers without qwen3_5", allow_module_level=True)

from ragdoll import paths
from ragdoll.config import run_config_from_dict
from ragdoll.finetune import train
from ragdoll.finetune.export import merge
from ragdoll.finetune.exposure import TRAIN_DATA, read_training_data
from ragdoll.finetune.sft import SFT_REPORT, SFT_VERSION, TEMPLATE_FILE, sft_file

WORDS = [
    "the",
    "river",
    "of",
    "is",
    "long",
    "how",
    "answer",
    "query",
    "plan",
    "about",
    "search",
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
]
SPECIAL = ["<|im_start|>", "<|im_end|>", "<pad>", "<unk>"]


def tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {w: i for i, w in enumerate(SPECIAL + WORDS)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>", eos_token="<|im_end|>"
    )
    fast.add_special_tokens({"additional_special_tokens": ["<|im_start|>"]})
    return fast


def tiny_base(directory: Path) -> Path:
    config = transformers.Qwen3_5Config(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "max_position_embeddings": 256,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 32,
        },
    )
    config.architectures = ["Qwen3_5ForConditionalGeneration"]
    torch.manual_seed(0)
    model = transformers.Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16)
    model.save_pretrained(str(directory))
    tiny_tokenizer().save_pretrained(str(directory))
    return directory


def tiny_sft(directory: Path, tokenizer, parity_ok: bool = True) -> Path:
    directory.mkdir(parents=True)
    texts = [
        ("<|im_start|> how long is the river", "the river is long <|im_end|>"),
        ("<|im_start|> query plan about a", "search a b <|im_end|>"),
        ("<|im_start|> answer c d", "e f g <|im_end|>"),
    ]

    def ids(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    rows = [{"prompt_ids": ids(p), "completion_ids": ids(c)} for p, c in texts]
    for split, chosen in (("train", rows * 4), ("validation", rows[:1])):
        with (directory / sft_file(split)).open("w") as out:
            for number, row in enumerate(chosen):
                out.write(json.dumps({"record": f"r{number}", "step": 0, **row}) + "\n")
    sample = {"record": "r0", "step": 0, "prompt": texts[0][0], "completion": texts[0][1]}
    sample["prompt_ids"] = ids(texts[0][0]) if parity_ok else [1, 2, 3]
    sample["completion_ids"] = ids(texts[0][1])
    report = {
        "version": SFT_VERSION,
        "splits": ["train", "validation"],
        "dataset_version": "tiny",
        "tokenizer": {"eos_id": tokenizer.convert_tokens_to_ids("<|im_end|>")},
        "parity_samples": [sample],
    }
    (directory / SFT_REPORT).write_text(json.dumps(report))
    (directory / TEMPLATE_FILE).write_text("{{ messages }}")
    return directory


def config(tmp_path, sft_dir, base_dir, name="t", **train_settings):
    return run_config_from_dict(
        {
            "name": name,
            "kind": "finetune",
            "seed": 3,
            "train": {
                "sft_dir": str(sft_dir),
                "base_model_dir": str(base_dir),
                "device": "cpu",
                "grad_accumulation": 2,
                "learning_rate": 0.01,
                "lora_r": 4,
                "lora_alpha": 8,
                "lora_dropout": 0.0,
                "warmup_ratio": 0.0,
                "gradient_checkpointing": False,
                **train_settings,
            },
        }
    )


@pytest.fixture
def resets(monkeypatch):
    calls = []

    def reset(port, run_dir):
        calls.append((port, run_dir))
        return {"database": train.TRAIN_DATABASE, "private": port is None, "reset": True}

    monkeypatch.setattr(train, "reset_training_database", reset)
    return calls


@pytest.fixture
def setup(tmp_path, monkeypatch, resets):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    base = tiny_base(tmp_path / "base")
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(base))
    return base, tokenizer


def test_lr_schedule():
    assert train.lr_factor(0, 10, 2) == 0.5
    assert train.lr_factor(1, 10, 2) == 1.0
    assert train.lr_factor(2, 10, 2) == pytest.approx(1.0)
    assert train.lr_factor(10, 10, 2) == pytest.approx(0.0)


def test_lora_targets_cover_both_attention_kinds(setup):
    base, _ = setup
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(str(base))
    from ragdoll.config import TrainConfig

    names = train.lora_targets(model, TrainConfig(sft_run="x").lora_targets)
    assert any("linear_attn.in_proj_qkv" in n for n in names)
    assert any("self_attn.q_proj" in n for n in names)
    assert any("mlp.down_proj" in n for n in names)
    assert not any("visual" in n or "lm_head" in n or "in_proj_a" in n for n in names)


def test_train_reduces_loss_saves_adapter_and_merges(setup, tmp_path):
    base, tokenizer = setup
    sft_dir = tiny_sft(tmp_path / "sft", tokenizer)
    run_dir, ok = train.run(
        config(tmp_path, sft_dir, base, max_steps=30, eval_every=10, evaluate_before=True)
    )
    assert ok
    report = json.loads((run_dir / train.TRAIN_REPORT).read_text())
    log = [json.loads(line) for line in (run_dir / train.TRAIN_LOG).read_text().splitlines()]
    assert len(log) == 30 and report["steps"] == 30
    first = sum(e["loss"] for e in log[:5]) / 5
    last = sum(e["loss"] for e in log[-5:]) / 5
    assert last < first - 0.4  # random tiny base, frozen except rank-4 adapters
    history = [h["validation_loss"] for h in report["validation_history"]]
    assert history[-1] < history[0]
    assert history[-1] < report["initial_validation_loss"]
    assert report["parity"]["mismatches"] == [] and report["lora"]["modules"] > 0
    assert report["parity"]["template"] == {"compared": 0, "differ": []}  # no messages kept
    assert (run_dir / train.ADAPTER_DIR / "adapter_config.json").is_file()
    recorded = read_training_data(run_dir)  # which data fed which steps, for probes
    assert [Path(s["sft_dir"]) for s in recorded["segments"]] == [sft_dir]
    (run_dir / TRAIN_DATA).unlink()
    assert read_training_data(run_dir) == recorded  # train.json of an older run says the same

    merged = merge(base, run_dir / train.ADAPTER_DIR, "TEMPLATE", tmp_path / "merged")
    assert (merged / "chat_template.jinja").read_text() == "TEMPLATE"
    assert (merged / "tokenizer.json").is_file()
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(str(merged))
    original = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(str(base))
    assert not any("lora" in name for name, _ in model.named_parameters())
    name = "model.language_model.layers.0.mlp.down_proj.weight"
    changed = dict(model.named_parameters())[name]
    assert not torch.equal(changed, dict(original.named_parameters())[name])


def test_check_mode_and_parity_failure(setup, tmp_path, resets):
    base, tokenizer = setup
    sft_dir = tiny_sft(tmp_path / "sft", tokenizer)
    run_dir, ok = train.run(
        config(tmp_path, sft_dir, base, epochs=1.0, gradient_checkpointing=True), check=True
    )
    check = json.loads((run_dir / train.CHECK_REPORT).read_text())
    assert ok and check["ok"] and check["estimated_hours"] >= 0
    assert check["mix"]["steps"] == [1, check["steps_planned"]]
    assert check["mix"]["coverage"] == 1.0
    assert not (run_dir / train.ADAPTER_DIR).exists()
    assert not (run_dir / TRAIN_DATA).exists()

    bad = tiny_sft(tmp_path / "sft-bad", tokenizer, parity_ok=False)
    run_dir, ok = train.run(config(tmp_path, bad, base, name="bad", max_steps=1))
    report = json.loads((run_dir / train.TRAIN_REPORT).read_text())
    assert not ok and report["parity"]["mismatches"] == ["r0 step 0 prompt"]
    assert resets == []


def test_continue_from_saved_adapter_after_interruption(setup, tmp_path, monkeypatch, resets):
    base, tokenizer = setup
    sft_dir = tiny_sft(tmp_path / "sft", tokenizer)
    original = config(tmp_path, sft_dir, base, max_steps=4, eval_every=2, checkpoint_every=0)
    optimizer_step = train.optimizer_step
    losses = iter((0.3, 0.4))
    monkeypatch.setattr(train, "evaluate_loss", lambda *args: next(losses))

    def interrupt(model, batch, optimizer, scheduler, settings, device, *rest):
        if scheduler.last_epoch == 3:
            raise train.TrainError("interrupted")
        return optimizer_step(model, batch, optimizer, scheduler, settings, device, *rest)

    monkeypatch.setattr(train, "optimizer_step", interrupt)
    with pytest.raises(train.TrainError, match="interrupted"):
        train.run(original)
    source = next((tmp_path / "runs" / "finetune").glob("*-t"))
    with (source / train.TRAIN_LOG).open("a") as log:
        log.write('{"step":\0')
    monkeypatch.setattr(train, "optimizer_step", optimizer_step)
    resumed, ok = train.run(
        config(
            tmp_path,
            sft_dir,
            base,
            name="resumed",
            max_steps=4,
            eval_every=2,
            resume_from=str(source),
        )
    )
    assert ok
    report = json.loads((resumed / train.TRAIN_REPORT).read_text())
    assert report["resume"] == {"checkpoint_step": 2, "optimizer": "reinitialized"}
    assert resets == [(None, source)]
    assert report["steps"] == 4 and report["best_step"] == 2
    log = [json.loads(line) for line in (resumed / train.TRAIN_LOG).read_text().splitlines()]
    assert [row["step"] for row in log] == [1, 2, 3, 4]
    assert log[-2]["lr"] == pytest.approx(0.01 * train.lr_factor(3, 4, 0))
    weights = "adapter_model.safetensors"
    assert (resumed / train.ADAPTER_DIR / weights).read_bytes() == (
        source / train.ADAPTER_DIR / weights
    ).read_bytes()


@pytest.mark.parametrize("quota", [False, True])
def test_rolling_checkpoint_restores_optimizer_schedule_and_rng(
    setup, tmp_path, monkeypatch, quota
):
    base, tokenizer = setup
    sft_dir = tiny_sft(tmp_path / "sft", tokenizer)
    settings = {
        "max_steps": 4,
        "eval_every": 2,
        "checkpoint_every": 1,
        "lora_dropout": 0.15,
        "max_hours": 72.0,
    }
    if quota:
        settings.update(batch_source="synth:guided", source_examples=1)
        for split in ("train", "validation"):
            path = sft_dir / sft_file(split)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for i, row in enumerate(rows):
                row.update(source="worlds" if i % 2 else "synth:guided", objective="plan")
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    uninterrupted, ok = train.run(config(tmp_path, sft_dir, base, name="full", **settings))
    assert ok
    optimizer_step = train.optimizer_step

    def interrupt(model, batch, optimizer, scheduler, settings, device, *rest):
        if scheduler.last_epoch == 3:
            raise train.TrainError("interrupted")
        return optimizer_step(model, batch, optimizer, scheduler, settings, device, *rest)

    monkeypatch.setattr(train, "optimizer_step", interrupt)
    with pytest.raises(train.TrainError, match="interrupted"):
        train.run(config(tmp_path, sft_dir, base, name="partial", **settings))
    source = next((tmp_path / "runs" / "finetune").glob("*-partial"))
    assert (source / train.CHECKPOINT).is_file()
    monkeypatch.setattr(train, "optimizer_step", optimizer_step)
    resumed, ok = train.run(
        config(
            tmp_path,
            sft_dir,
            base,
            name="exact",
            resume_from=str(source),
            **{**settings, "max_hours": 60.0},
        )
    )
    assert ok
    report = json.loads((resumed / train.TRAIN_REPORT).read_text())
    assert report["resume"] == {"checkpoint_step": 3, "optimizer": "restored"}
    assert report["settings"]["max_hours"] == 60.0
    if quota:
        assert report["mix"]["sources"]["synth:guided"]["seen"] == 4
        last = json.loads((resumed / train.TRAIN_LOG).read_text().splitlines()[-1])
        assert set(last["objective_losses"]) == {"synth:guided/plan"}
    weights = "adapter_model.safetensors"
    assert (resumed / train.LAST_ADAPTER_DIR / weights).read_bytes() == (
        uninterrupted / train.LAST_ADAPTER_DIR / weights
    ).read_bytes()
    assert not (resumed / train.CHECKPOINT).with_suffix(".tmp").exists()


def test_resume_with_new_learning_rate_and_data(setup, tmp_path, monkeypatch):
    base, tokenizer = setup
    old = tiny_sft(tmp_path / "old", tokenizer)
    new = tiny_sft(tmp_path / "new", tokenizer)
    report = json.loads((new / train.SFT_REPORT).read_text())
    (new / train.SFT_REPORT).write_text(json.dumps({**report, "dataset_version": "new"}))
    options = {"max_steps": 6, "eval_every": 2, "checkpoint_every": 1}
    optimizer_step, evaluate_loss = train.optimizer_step, train.evaluate_loss

    def interrupt_at(last):
        def step(model, batch, optimizer, scheduler, settings, device, *rest):
            if scheduler.last_epoch == last:
                raise train.TrainError("interrupted")
            return optimizer_step(model, batch, optimizer, scheduler, settings, device, *rest)

        return step

    # The old validation split gives losses that no later measurement could beat.
    monkeypatch.setattr(train, "evaluate_loss", lambda *args: 1e-6)
    monkeypatch.setattr(train, "optimizer_step", interrupt_at(3))
    with pytest.raises(train.TrainError, match="interrupted"):
        train.run(config(tmp_path, old, base, name="first", **options))
    first = next((tmp_path / "runs" / "finetune").glob("*-first"))
    monkeypatch.setattr(train, "evaluate_loss", evaluate_loss)
    with pytest.raises(train.TrainError, match="original training settings"):
        train.run(config(tmp_path, new, base, name="refused", resume_from=str(first), **options))

    changed = {"resume_from": str(first), "resume_new_data": True, "resume_learning_rate": 0.0075}
    monkeypatch.setattr(train, "optimizer_step", interrupt_at(5))
    with pytest.raises(train.TrainError, match="interrupted"):
        train.run(config(tmp_path, new, base, name="second", **options, **changed))
    second = next((tmp_path / "runs" / "finetune").glob("*-second"))
    monkeypatch.setattr(train, "optimizer_step", optimizer_step)

    # Recovery of the changed run needs neither option and keeps the new schedule.
    third, ok = train.run(
        config(tmp_path, new, base, name="third", resume_from=str(second), **options)
    )
    assert ok
    rows = [json.loads(line) for line in (third / train.TRAIN_LOG).read_text().splitlines()]
    assert [row["step"] for row in rows] == [1, 2, 3, 4, 5, 6]
    factor = [train.lr_factor(step, 6, 0) for step in range(7)]
    assert rows[2]["lr"] == pytest.approx(0.01 * factor[3])
    for row in rows[3:]:
        assert row["lr"] == pytest.approx(0.0075 * factor[row["step"]] / factor[3])
    assert rows[-1]["lr"] == 0
    assert rows[1]["previous_validation_loss"] == 1e-6 and rows[1]["validation_loss"] > 1e-3
    final = json.loads((third / train.TRAIN_REPORT).read_text())
    assert final["dataset_version"] == "new"
    assert final["best_validation_loss"] == min(r["validation_loss"] for r in rows[1::2])
    # Both later runs know that the first three steps came from the old data.
    for resumed in (second, third):
        segments = read_training_data(resumed)["segments"]
        assert [(Path(s["sft_dir"]), s["after_step"]) for s in segments] == [(old, 0), (new, 3)]


def test_resume_with_faster_decay_is_kept_by_later_resumes(setup, tmp_path, monkeypatch):
    base, tokenizer = setup
    sft_dir = tiny_sft(tmp_path / "sft", tokenizer)
    options = {"max_steps": 8, "eval_every": 4, "checkpoint_every": 1}
    optimizer_step = train.optimizer_step

    def interrupted(name, last, **more):
        def step(model, batch, optimizer, scheduler, settings, device, *rest):
            if scheduler.last_epoch == last:
                raise train.TrainError("interrupted")
            return optimizer_step(model, batch, optimizer, scheduler, settings, device, *rest)

        monkeypatch.setattr(train, "optimizer_step", step)
        with pytest.raises(train.TrainError, match="interrupted"):
            train.run(config(tmp_path, sft_dir, base, name=name, **options, **more))
        monkeypatch.setattr(train, "optimizer_step", optimizer_step)
        return str(next((tmp_path / "runs" / "finetune").glob(f"*-{name}")))

    first = interrupted("first", 3)
    second = interrupted("second", 5, resume_from=first, resume_lr_decay=2.0)
    # A new rate on top of a bent schedule starts at that rate and keeps the bend.
    third, ok = train.run(
        config(
            tmp_path,
            sft_dir,
            base,
            name="third",
            resume_from=second,
            resume_learning_rate=0.002,
            **options,
        )
    )
    assert ok
    rows = [json.loads(line) for line in (third / train.TRAIN_LOG).read_text().splitlines()]
    factor = [train.lr_factor(step, 8, 0) for step in range(9)]
    bent = [factor[3] * (f / factor[3]) ** 2 for f in factor]
    rates = [row["lr"] for row in rows]
    assert rates[:3] == pytest.approx([0.01 * f for f in factor[1:4]])
    assert rates[3:5] == pytest.approx([0.01 * bent[4], 0.01 * bent[5]])
    assert rates[5:] == pytest.approx([0.002 * bent[s] / bent[5] for s in (6, 7, 8)])
    assert rates[-1] == 0 and all(bent[s] < factor[s] for s in range(4, 8))
    report = json.loads((third / train.TRAIN_REPORT).read_text())
    assert report["lr_decay"] == {"step": 3, "start": pytest.approx(factor[3]), "power": 2.0}


def test_opt_in_scoring_wraps_optimizer_and_shuts_down(setup, tmp_path, monkeypatch):
    from contextlib import contextmanager

    from ragdoll.finetune import checkpoint_eval

    base, tokenizer = setup
    sft_dir = tiny_sft(tmp_path / "sft", tokenizer)
    calls = []

    @contextmanager
    def worker(settings, run_dir, peft_config, started):
        assert settings.every_hours == 2.5
        assert peft_config.r == 4
        assert not (run_dir / train.TRAIN_LOG).exists()
        calls.append("started")
        try:
            yield
        finally:
            assert (run_dir / train.CHECKPOINT).is_file()
            calls.append("stopped")

    monkeypatch.setattr(checkpoint_eval, "scoring_worker", worker)
    _, ok = train.run(
        config(
            tmp_path,
            sft_dir,
            base,
            max_steps=2,
            checkpoint_eval={"config": "score.toml", "every_hours": 2.5},
        )
    )
    assert ok
    assert calls == ["started", "stopped"]


def test_time_based_checkpoint_without_step_interval(setup, tmp_path, monkeypatch):
    base, tokenizer = setup
    sft_dir = tiny_sft(tmp_path / "sft", tokenizer)
    clock = iter((0, 60, 120, 185, 210, 230))
    monkeypatch.setattr(train, "monotonic", lambda: next(clock))
    saved = []
    save = train.save_checkpoint

    def record(path, state):
        saved.append(state["step"])
        save(path, state)

    monkeypatch.setattr(train, "save_checkpoint", record)
    _, ok = train.run(
        config(
            tmp_path,
            sft_dir,
            base,
            max_steps=5,
            eval_every=0,
            checkpoint_every=0,
            checkpoint_interval_seconds=180,
        )
    )
    assert ok
    assert saved == [3, 4, 5]


def test_check_refuses_nonfinite_losses(setup, tmp_path, monkeypatch):
    base, tokenizer = setup
    sft_dir = tiny_sft(tmp_path / "sft", tokenizer)
    monkeypatch.setattr(train, "optimizer_step", lambda *args: float("inf"))

    run_dir, ok = train.run(config(tmp_path, sft_dir, base), check=True)

    assert not ok
    assert not json.loads((run_dir / train.CHECK_REPORT).read_text())["ok"]


@pytest.mark.parametrize(("min_epochs", "expected_step"), [(0.0, 3), (0.6, 4)])
def test_validation_plateau_stops_and_keeps_lowest_loss(
    setup, tmp_path, monkeypatch, min_epochs, expected_step
):
    base, tokenizer = setup
    sft_dir = tiny_sft(tmp_path / "sft", tokenizer)
    losses = iter((0.8, 0.78, 0.77, 0.79))
    monkeypatch.setattr(train, "evaluate_loss", lambda *args: next(losses))
    run_dir, ok = train.run(
        config(
            tmp_path,
            sft_dir,
            base,
            max_steps=8,
            eval_every=1,
            early_stopping_patience=2,
            early_stopping_min_delta=0.05,
            early_stopping_min_epochs=min_epochs,
        )
    )
    report = json.loads((run_dir / train.TRAIN_REPORT).read_text())
    assert ok and report["stop_reason"] == "validation_plateau"
    assert report["steps"] == expected_step
    assert report["best_step"] == 3
    assert report["steps_planned"] == 8 and report["best_validation_loss"] == 0.77
    assert (run_dir / train.ADAPTER_DIR / "adapter_config.json").is_file()
    assert (run_dir / train.LAST_ADAPTER_DIR / "adapter_config.json").is_file()


def test_time_budget_validates_and_stops(setup, tmp_path, monkeypatch):
    base, tokenizer = setup
    sft_dir = tiny_sft(tmp_path / "sft", tokenizer)
    losses = iter((0.8, 0.7))
    monkeypatch.setattr(train, "evaluate_loss", lambda *args: next(losses))
    clock = itertools.count(0, 1000)
    monkeypatch.setattr(train.time, "time", lambda: float(next(clock)))
    run_dir, ok = train.run(
        config(tmp_path, sft_dir, base, max_steps=8, eval_every=0, max_hours=0.5)
    )
    report = json.loads((run_dir / train.TRAIN_REPORT).read_text())
    rows = [json.loads(line) for line in (run_dir / train.TRAIN_LOG).read_text().splitlines()]
    assert ok and report["stop_reason"] == "time_limit"
    assert report["steps"] < 8 and report["best_step"] == report["steps"]
    assert rows[-1]["stop_reason"] == "time_limit" and rows[-1]["validation_loss"] == 0.8
    assert (run_dir / train.ADAPTER_DIR / "adapter_config.json").is_file()


@pytest.mark.parametrize(("configured", "expected"), [(None, "0"), ("1", "1")])
def test_cli_defaults_to_local_kernels(monkeypatch, tmp_path, configured, expected):
    monkeypatch.setenv("USE_HUB_KERNELS", expected)
    if configured is None:
        monkeypatch.delenv("USE_HUB_KERNELS")

    def run(config, *, check):
        assert os.environ["USE_HUB_KERNELS"] == expected
        return tmp_path, True

    monkeypatch.setattr(train, "run", run)
    assert train.main([str(paths.REPO_ROOT / "configs/agentic-1k-train.toml")]) == 0


def test_warm_start_from_another_runs_adapter(setup, tmp_path, resets):
    base, tokenizer = setup
    sft_dir = tiny_sft(tmp_path / "sft", tokenizer)
    first, ok = train.run(config(tmp_path, sft_dir, base, name="first", max_steps=6))
    assert ok
    warm, ok = train.run(
        config(tmp_path, sft_dir, base, name="warm", max_steps=2, init_adapter=str(first))
    )
    assert ok
    report = json.loads((warm / train.TRAIN_REPORT).read_text())
    assert report["init_adapter"] == str(first / train.ADAPTER_DIR)
    cold = [json.loads(line) for line in (first / train.TRAIN_LOG).read_text().splitlines()]
    log = [json.loads(line) for line in (warm / train.TRAIN_LOG).read_text().splitlines()]
    assert log[0]["loss"] < cold[0]["loss"]  # starts from the trained adapter
    best = json.loads((first / train.TRAIN_REPORT).read_text())["best_step"]
    started = {"adapter": str(first / train.ADAPTER_DIR), "step": best}
    assert read_training_data(warm)["warm_start"] == started
    named, ok = train.run(
        config(tmp_path, sft_dir, base, name="named", max_steps=1, init_run="first")
    )
    assert ok
    named_report = json.loads((named / train.TRAIN_REPORT).read_text())
    assert named_report["init_adapter"] == str(first / train.ADAPTER_DIR)
    assert resets == [(None, first), (None, warm), (None, named)]
    assert named_report["cheetah"]["reset"]
    with pytest.raises(train.TrainError, match="no LoRA adapter"):
        train.run(config(tmp_path, sft_dir, base, name="bad", init_adapter=str(tmp_path)))


def test_kept_adapters_survive_a_resume_and_match_their_step(setup, tmp_path):
    base, tokenizer = setup
    sft_dir = tiny_sft(tmp_path / "sft", tokenizer)
    settings = {"max_steps": 6, "eval_every": 2, "checkpoint_every": 1, "keep_adapters": True}
    source, ok = train.run(config(tmp_path, sft_dir, base, **settings))
    assert ok
    kept = {train.kept_step(path) for path in (source / train.KEPT_ADAPTERS_DIR).iterdir()}
    assert kept == {2, 4, 6} == set(train.saved_adapters(source))
    weights = "adapter_model.safetensors"
    best = json.loads((source / train.TRAIN_REPORT).read_text())["best_step"]
    same = (source / train.ADAPTER_DIR / weights).read_bytes()
    assert (train.kept_adapter(source, best) / weights).read_bytes() == same
    first, last = (train.kept_adapter(source, step) / weights for step in (2, 6))
    assert first.read_bytes() != last.read_bytes()

    # An interrupted run leaves its earlier adapters behind: recovery takes them along,
    # and turning the option on for the recovery is allowed.
    state = torch.load(source / train.CHECKPOINT, weights_only=True)
    assert state["step"] == 6
    resumed, ok = train.run(
        config(tmp_path, sft_dir, base, name="again", **settings, resume_from=str(source))
    )
    assert ok and set(train.saved_adapters(resumed)) == {2, 4, 6}

    # Without the option only the best and the last adapter are there.
    plain = {**settings, "keep_adapters": False}
    other, ok = train.run(config(tmp_path, sft_dir, base, name="plain", **plain))
    assert ok and not (other / train.KEPT_ADAPTERS_DIR).exists()
    assert set(train.saved_adapters(other)) <= {best, 6}


def test_validation_subset_is_fixed_by_key():
    examples = [train.Example([1], [2], f"r{n}:0") for n in range(10)]
    subset = train.validation_subset(examples, 4)
    assert len(subset) == 4 and subset == train.validation_subset(list(reversed(examples)), 4)
    assert train.validation_subset(examples, None) == examples
    assert train.validation_subset(examples, 99) == examples


@pytest.mark.parametrize("weight", [1.0, 6.0])
@pytest.mark.parametrize("average", [False, True])
@pytest.mark.parametrize("scale", [1.0, 1.5])
@pytest.mark.parametrize("decision", [1.0, 4.0])
def test_first_token_weight_matches_explicit_completion_gradient(weight, average, scale, decision):
    from types import SimpleNamespace

    from ragdoll.config import TrainConfig

    class NextToken(torch.nn.Embedding):
        def forward(self, input_ids, logits_to_keep):
            return SimpleNamespace(logits=super().forward(input_ids[:, -logits_to_keep:]))

    model = NextToken(7, 7)
    before = model.weight.detach().clone().requires_grad_()
    # Row zero only predicts a prompt token. Rows 1 and 4 predict first completions.
    batch = [train.Example([0, 1], [2, 3, 6]), train.Example([0, 4], [5, 6])]
    per_token = torch.nn.functional.cross_entropy(
        before[[1, 2, 3, 4, 5]], torch.tensor([2, 3, 6, 5, 6]), reduction="none"
    )
    batch[0].action_index = 1
    batch[1].passage_answer_index = 0
    weights = torch.tensor([weight, decision, 1, weight + 2, 1])
    if average:
        weights[:3] /= weights[:3].sum()
        weights[3:] /= weights[3:].sum()
    batch[0].loss_scale = scale
    weights[:3] *= scale
    expected = (per_token * weights).sum() / weights.sum()
    expected.backward()
    assert train.evaluate_loss(model, batch, "cpu") == pytest.approx(
        per_token.detach().mean().item()
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
    settings = TrainConfig(
        sft_run="tiny",
        first_token_weight=weight,
        plan_action_weight=decision,
        passage_answer_weight=3,
        max_grad_norm=10,
        average_examples=average,
    )
    result = train.optimizer_step(model, batch, optimizer, scheduler, settings, "cpu")
    assert result == pytest.approx(expected.item())
    torch.testing.assert_close(model.weight, before - before.grad)


def test_training_with_padded_passes_matches_one_by_one(setup, tmp_path):
    base_dir, tokenizer = setup
    sft_dir = tiny_sft(tmp_path / "sft", tokenizer)

    def losses(name, pass_tokens):
        settings = {"max_steps": 4, "pass_tokens": pass_tokens}
        run_dir, ok = train.run(config(tmp_path, sft_dir, base_dir, name=name, **settings))
        assert ok
        rows = [json.loads(line) for line in (run_dir / train.TRAIN_LOG).open()]
        return [r["loss"] for r in rows], rows[-1]["validation_loss"]

    alone, together = losses("alone", 0), losses("together", 64)
    assert together[0] == pytest.approx(alone[0], rel=2e-2)
    assert together[1] == pytest.approx(alone[1], rel=2e-2)


def test_passes_respect_the_padded_budget():
    examples = [train.Example([0] * n, [1], str(n)) for n in (9, 1, 4, 2, 29)]
    assert [[e.key for e in g] for g in train.passes(examples, 0)] == [
        ["9"],
        ["1"],
        ["4"],
        ["2"],
        ["29"],
    ]
    groups = train.passes(examples, 15)
    # 3 x 5 tokens fit; 10 does not join them; 30 is over the budget and goes alone.
    assert [[e.key for e in g] for g in groups] == [["1", "2", "4"], ["9"], ["29"]]


@pytest.mark.parametrize("average", [False, True])
def test_padded_passes_give_the_same_loss_and_gradients(tmp_path, average):
    """On the real architecture: linear-attention, convolution and full-attention layers."""
    from ragdoll.config import TrainConfig

    base = tiny_base(tmp_path / "base")
    generator = torch.Generator().manual_seed(3)

    def ids(n):
        return torch.randint(4, 22, (n,), generator=generator).tolist()

    # Lengths on both sides of the 64-token chunks of the linear attention.
    batch = [train.Example(ids(p), ids(c)) for p, c in ((5, 3), (70, 9), (130, 1), (12, 20))]

    batch[1].action_index = 3
    batch[3].passage_answer_index = 4

    def measure(pass_tokens):
        model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
            str(base), dtype=torch.float32
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
        settings = TrainConfig(
            sft_run="t",
            pass_tokens=pass_tokens,
            first_token_weight=3,
            plan_action_weight=6,
            passage_answer_weight=5,
            average_examples=average,
            max_grad_norm=1e9,
        )
        validation = train.evaluate_loss(model, batch, "cpu", pass_tokens)
        before = [p.detach().clone() for p in model.parameters()]
        loss = train.optimizer_step(model, batch, optimizer, scheduler, settings, "cpu")
        steps = [b - p.detach() for b, p in zip(before, model.parameters(), strict=True)]
        return validation, loss, torch.cat([s.flatten() for s in steps])

    assert len(train.passes(batch, 600)) == 1
    alone, together = measure(0), measure(600)
    assert together[0] == pytest.approx(alone[0], rel=1e-5)
    assert together[1] == pytest.approx(alone[1], rel=1e-5)
    assert alone[2].abs().max() > 1e-3
    torch.testing.assert_close(together[2], alone[2], rtol=1e-3, atol=1e-5)


def test_old_checkpoint_requires_uniform_weight(tmp_path):
    original = config(tmp_path, tmp_path / "sft", tmp_path / "base")
    saved = train.config_to_dict(original)
    assert saved["train"].pop("first_token_weight") == 1
    assert saved["train"].pop("plan_action_weight") == 1
    assert saved["train"].pop("passage_answer_weight") == 1
    assert saved["train"].pop("mixed_batches") is False
    assert saved["train"].pop("cheetah_port") is None
    assert saved["train"].pop("pass_tokens") == 0
    (tmp_path / train.RUN_RECORD_FILE).write_text(json.dumps({"config": saved}))
    (tmp_path / train.TRAIN_LOG).write_text('{"step": 1}\n')
    assert train.recovery_rows(tmp_path, original, 1) == [{"step": 1}]
    weighted = config(tmp_path, tmp_path / "sft", tmp_path / "base", first_token_weight=6)
    with pytest.raises(train.TrainError, match="original training settings"):
        train.recovery_rows(tmp_path, weighted, 1)


def test_planned_mix_counts_what_the_steps_see(tmp_path):
    names = ["musique"] * 60 + ["synth:guided"] * 20
    examples = [train.Example([1], [2], str(i), "plan", s) for i, s in enumerate(names)]
    settings = replace(config(tmp_path, tmp_path, tmp_path).train, grad_accumulation=4)
    short = train.planned_mix(examples, settings, 3, 0, 5)
    assert (short["steps"], short["examples"], short["coverage"]) == ([1, 5], 20, 0.25)
    expected = [
        e.source
        for batch in itertools.islice(train.training_batches(examples, 4, 3), 5)
        for e in batch
    ]
    assert short["sources"]["musique"] == {
        "seen": expected.count("musique"),
        "share": expected.count("musique") / 20,
        "available": 60,
    }
    twice = train.planned_mix(examples, settings, 3, 0, 40)
    assert twice["coverage"] == 1.0 and twice["sources"]["synth:guided"]["seen"] == 40
    # New data on resume: only the remaining steps count.
    assert train.planned_mix(examples, settings, 3, 30, 40)["examples"] == 40


def test_mixed_permutation_and_resume():
    examples = [
        train.Example([1], [2], str(i), kind)
        for i, kind in enumerate(["evidence"] * 8 + ["citation"] * 4 + ["plan"] * 4)
    ]

    def batches(seed):
        return list(itertools.islice(train.training_batches(examples, 4, seed, mixed=True), 8))

    result = batches(3)
    assert result == batches(3) and result != batches(4)
    assert all(
        sorted(e.objective for e in b) == ["citation", "evidence", "evidence", "plan"]
        for b in result
    )
    for epoch in (result[:4], result[4:]):
        assert sorted(e.key for b in epoch for e in b) == sorted(e.key for e in examples)
    resumed = train.training_batches(examples, 4, 3, mixed=True)
    assert list(itertools.islice(resumed, 3, 8)) == result[3:]


def test_mixed_loss_keeps_token_denominator(monkeypatch):
    examples = [
        train.Example([1], [1], "a", "plan"),
        train.Example([2], [1, 2, 3], "b", "evidence"),
    ]
    monkeypatch.setattr(
        train, "evaluate_loss", lambda m, group, *_: 1.0 if group[0].key == "a" else 3.0
    )
    loss, details = train.validation_losses(None, examples, "cpu", mixed=True)
    assert details == {"plan": 1.0, "evidence": 3.0} and loss == 2.5
    examples = [replace(e, source=e.key, objective="plan") for e in examples]
    loss, details = train.validation_losses(None, examples, "cpu", mixed=False, by_source=True)
    assert details == {"a/plan": 1.0, "b/plan": 3.0} and loss == 2.5


def test_mixed_warm_checkpoint_recovery_preserves_order_and_skips_reset(
    setup, tmp_path, resets, monkeypatch
):
    base, tokenizer = setup
    source = tiny_sft(tmp_path / "sft", tokenizer)
    with pytest.raises(train.TrainError, match="needs evidence"):
        train.run(config(tmp_path, source, base, mixed_batches=True))
    assert not resets
    first, ok = train.run(config(tmp_path, source, base, name="seed", max_steps=1))
    assert ok
    path = source / sft_file("train")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for i, row in enumerate(rows):
        row["objective"] = ["evidence", "plan", "citation"][i % 3]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (source / sft_file("validation")).write_text(
        "".join(json.dumps(row) + "\n" for row in rows[:3])
    )
    opts = {
        "init_run": "seed",
        "mixed_batches": True,
        "max_steps": 4,
        "checkpoint_every": 1,
        "eval_every": 2,
        "evaluate_before": True,
        "cheetah_port": 4000,
    }
    full, ok = train.run(config(tmp_path, source, base, name="full", **opts))
    assert ok
    optimizer_step = train.optimizer_step

    def interrupt(model, batch, optimizer, scheduler, settings, device, *rest):
        if scheduler.last_epoch == 3:
            raise train.TrainError("interrupt")
        return optimizer_step(model, batch, optimizer, scheduler, settings, device, *rest)

    monkeypatch.setattr(train, "optimizer_step", interrupt)
    with pytest.raises(train.TrainError, match="interrupt"):
        train.run(config(tmp_path, source, base, name="partial", **opts))
    partial = next(full.parent.glob("*-partial"))
    monkeypatch.setattr(train, "optimizer_step", optimizer_step)
    resumed, ok = train.run(
        config(tmp_path, source, base, name="continue", resume_from=str(partial), **opts)
    )
    assert ok and resets == [(None, first), (4000, full), (4000, partial)]
    report = json.loads((resumed / train.TRAIN_REPORT).read_text())
    assert report["objectives"]["train"] == {"evidence": 4, "plan": 4, "citation": 4}
    assert set(report["initial_objective_losses"]) == {"evidence", "plan", "citation"}
    assert (
        report["validation_history"]
        == json.loads((full / train.TRAIN_REPORT).read_text())["validation_history"]
    )
    weights = Path(train.LAST_ADAPTER_DIR) / "adapter_model.safetensors"
    assert (resumed / weights).read_bytes() == (full / weights).read_bytes()
    with pytest.raises(train.TrainError, match="original training settings"):
        train.run(
            config(
                tmp_path,
                source,
                base,
                name="changed",
                resume_from=str(partial),
                **{**opts, "init_run": "unrelated"},
            )
        )


def test_training_stops_before_model_on_failed_reset(setup, monkeypatch, tmp_path):
    base, tokenizer = setup
    source = tiny_sft(tmp_path / "sft", tokenizer)

    def rejected(*args):
        raise train.GraphStoreError("RESET_DB failed")

    monkeypatch.setattr(train, "reset_training_database", rejected)
    monkeypatch.setattr(
        train, "load_base", lambda *args: pytest.fail("loaded model after failed reset")
    )
    with pytest.raises(train.GraphStoreError, match="RESET_DB"):
        train.run(config(tmp_path, source, base, max_steps=1))


def test_guarded_resume_keeps_initial_decisions_and_selected_weights(
    setup, tmp_path, resets, monkeypatch
):
    base, tokenizer = setup
    source = tiny_sft(tmp_path / "sft", tokenizer)
    for split in ("train", "validation"):
        path = source / sft_file(split)
        row = json.loads(path.read_text().splitlines()[0])
        path.write_text(
            "".join(
                json.dumps(row | {"objective": name}) + "\n" for name in train.selection.OBJECTIVES
            )
        )
    monkeypatch.setattr(train.selection, "validation_records", lambda *args: {})
    stats = iter([0, 0, 1, 1])

    def decisions(*args):
        return {"gold_errors": next(stats), "false_refusals": 0, "missed_refusals": 0}

    monkeypatch.setattr(train.selection, "decisions", decisions)
    losses = iter([0.3, 0.2, 0.1, 0.05])

    def validation(*args, **kwargs):
        loss = next(losses)
        return loss, dict.fromkeys(train.selection.OBJECTIVES, loss)

    monkeypatch.setattr(train, "validation_losses", validation)
    opts = {
        "mixed_batches": True,
        "evaluate_before": True,
        "guarded_selection": True,
        "eval_every": 1,
        "max_steps": 3,
        "checkpoint_every": 1,
    }
    original = train.optimizer_step

    def interrupt(model, batch, optimizer, scheduler, settings, device, *rest):
        if scheduler.last_epoch == 2:
            raise train.TrainError("interrupt")
        return original(model, batch, optimizer, scheduler, settings, device)

    monkeypatch.setattr(train, "optimizer_step", interrupt)
    with pytest.raises(train.TrainError, match="interrupt"):
        train.run(config(tmp_path, source, base, **opts))
    first = resets[0][1]
    monkeypatch.setattr(train, "optimizer_step", original)
    run, ok = train.run(
        config(tmp_path, source, base, name="continue", resume_from=str(first), **opts)
    )
    assert ok and len(resets) == 1
    result = json.loads((run / train.TRAIN_REPORT).read_text())
    assert result["guard_passed"] and result["initial_validation_loss"] == 0.3
    assert result["best_step"] == 1 and result["best_validation_loss"] == 0.2
    assert result["validation_history"][-1]["validation_loss"] == 0.05
    weights = Path(train.ADAPTER_DIR) / "adapter_model.safetensors"
    assert (run / weights).read_bytes() == (first / weights).read_bytes()


@pytest.mark.parametrize("pass_tokens", [0, 600])
def test_example_log_shows_each_prompt_and_never_changes_training(setup, tmp_path, pass_tokens):
    base, tokenizer = setup
    sft_dir = tiny_sft(tmp_path / "sft", tokenizer)
    weights = Path(train.LAST_ADAPTER_DIR) / "adapter_model.safetensors"
    options = {
        "max_steps": 3,
        "eval_every": 2,
        "evaluate_before": True,
        "lora_dropout": 0.1,
        "first_token_weight": 2.0,
        "pass_tokens": pass_tokens,
    }

    def trained(name, every):
        settings = {**options, "transcript_every": every}
        return train.run(config(tmp_path, sft_dir, base, name=name, **settings))[0]

    silent, logged = trained("silent", 0), trained("logged", 2)
    assert (silent / weights).read_bytes() == (logged / weights).read_bytes()
    assert not (silent / train.EXAMPLES_FILE).exists()
    assert not (silent / "transcripts").exists()

    rows = [json.loads(line) for line in (logged / train.EXAMPLES_FILE).read_text().splitlines()]
    assert [(r["phase"], r["step"]) for r in rows] == [
        ("validation", 0),
        *[("train", 1)] * 2,
        *[("train", 2)] * 2,
        ("validation", 2),
        *[("train", 3)] * 2,
        ("validation", 3),
    ]
    log = [json.loads(line) for line in (logged / train.TRAIN_LOG).read_text().splitlines()]
    assert rows[5]["loss"] == pytest.approx(log[1]["validation_loss"], abs=1e-5)
    first = rows[0]
    assert first["record"] == "r0" and first["sft_step"] == 0
    shown = json.loads((sft_dir / sft_file("validation")).read_text())
    assert first["target"] == tokenizer.decode(shown["completion_ids"])
    assert first["wrong_tokens"] == len(first["misses"]) > 0  # an untrained random model

    names = sorted(path.name for path in (logged / "transcripts").iterdir())
    assert names == [
        "learning-step-000001.md",
        "learning-step-000002.md",
        "validation-step-000000.md",
        "validation-step-000002.md",
        "validation-step-000003.md",
    ]
    text = (logged / "transcripts" / "validation-step-000000.md").read_text()
    assert tokenizer.decode(shown["prompt_ids"]) in text and "**Reference reply:**" in text
    assert f'expected "{first["misses"][0]["expected"]}"' in text


def test_transcript_setting_may_change_on_recovery(tmp_path):
    original = config(tmp_path, tmp_path / "sft", tmp_path / "base")
    saved = train.config_to_dict(original)
    del saved["train"]["transcript_every"]  # a run from before the setting
    (tmp_path / train.RUN_RECORD_FILE).write_text(json.dumps({"config": saved}))
    (tmp_path / train.TRAIN_LOG).write_text('{"step": 1}\n')
    changed = config(tmp_path, tmp_path / "sft", tmp_path / "base", transcript_every=5)
    assert train.recovery_rows(tmp_path, changed, 1) == [{"step": 1}]


def test_source_quota_cycles_separately_and_matches_planned_mix(tmp_path):
    examples = [
        train.Example([1], [2], str(i), "plan", "synth:guided" if i < 6 else "musique")
        for i in range(19)
    ]
    options = {"batch_source": "synth:guided", "source_examples": 2}
    settings = config(
        tmp_path, tmp_path, tmp_path, grad_accumulation=5, max_steps=10, **options
    ).train
    batches = list(itertools.islice(train.training_batches(examples, 5, 3, **options), 10))
    assert all(
        len(batch) == 5 and sum(e.source == "synth:guided" for e in batch) == 2 for batch in batches
    )
    assert len({e.key for batch in batches[:3] for e in batch}) == 15
    assert batches[4:] == list(
        itertools.islice(train.training_batches(examples, 5, 3, **options), 4, 10)
    )
    mix = train.planned_mix(examples, settings, 3, 0, 10)
    assert mix["tokens"] == 100
    assert mix["sources"]["synth:guided"] == {"seen": 20, "share": 0.4, "available": 6}
    with pytest.raises(train.TrainError, match="cannot fill"):
        train.planned_mix(examples[5:], settings, 3, 0, 10)


def test_feedback_updates_restores_and_stops_on_generated_validation(setup, tmp_path, monkeypatch):
    from ragdoll.finetune import feedback
    from ragdoll.records import iter_records

    base, tokenizer = setup
    sft = tiny_sft(tmp_path / "sft", tokenizer)
    report = json.loads((sft / SFT_REPORT).read_text())
    dataset = paths.REPO_ROOT / "datasets/agentic-1k-v3"
    report.update(
        dataset_dir=str(dataset),
        dataset_version=json.loads((dataset / "manifest.json").read_text())["dataset_version"],
    )
    (sft / SFT_REPORT).write_text(json.dumps(report))
    for split in ("train", "validation"):
        path = sft / sft_file(split)
        records = (
            r
            for r in iter_records(dataset / f"{split}.jsonl")
            if r.trace and r.answerable and r.citations
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for i, row in enumerate(rows):
            row.update(record=next(records).id, objective="citation", source="a" if i % 2 else "b")
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    # Exercise generation on the real tiny model once, then script the checks to
    # force validation to disagree with the decreasing loss and test a resume.
    monkeypatch.setattr(feedback, "MAX_TOKENS", 6)
    settings = {
        "max_steps": 6,
        "eval_every": 1,
        "feedback_per_group": 1,
        "feedback_keep_initial": True,
        "evaluate_before": True,
        "early_stopping_patience": 2,
        "checkpoint_every": 1,
        "transcript_every": 0,
    }
    original = feedback.greedy_reply
    checks = []

    def reply(model, tokenizer, device, row, limit):
        if not checks:
            text, ended = original(model, tokenizer, device, row, limit)
            assert isinstance(text, str) and isinstance(ended, bool)
        checks.append(row.key)
        return "reply", True

    monkeypatch.setattr(feedback, "greedy_reply", reply)

    def verdict(record, objective, reference, reply):
        if record.split == "validation":
            return "pass" if len(checks) == 6 else "wrong_answer"
        return "pass" if len(checks) % 3 == 1 else "wrong_answer"

    monkeypatch.setattr(feedback, "verdict", verdict)
    monkeypatch.setattr(train, "validation_losses", lambda *a, **kw: (1 / (len(checks) + 1), {}))
    full, ok = train.run(config(tmp_path, sft, base, name="full", **settings))
    result = json.loads((full / train.TRAIN_REPORT).read_text())
    assert ok and result["steps"] == 3 and result["best_step"] == 1
    assert result["validation_errors_reduced_by"] == 1
    assert result["stop_reason"] == "validation_plateau"
    assert result["initial_feedback"]["weights"] == {
        "a/citation": 1,
        "b/citation": pytest.approx(4 / 3),
    }
    assert (full / "feedback/step-000001.json").is_file()
    assert result["validation_history"][-1]["validation_loss"] < result["best_validation_loss"]
    checks.clear()
    original_step = train.optimizer_step

    def interrupt(model, batch, optimizer, scheduler, *args):
        if scheduler.last_epoch == 2:
            raise train.TrainError("interrupt")
        return original_step(model, batch, optimizer, scheduler, *args)

    monkeypatch.setattr(train, "optimizer_step", interrupt)
    with pytest.raises(train.TrainError, match="interrupt"):
        train.run(config(tmp_path, sft, base, name="partial", **settings))
    partial = next((tmp_path / "runs/finetune").glob("*-partial"))
    monkeypatch.setattr(train, "optimizer_step", original_step)
    resumed, ok = train.run(
        config(tmp_path, sft, base, name="resumed", resume_from=str(partial), **settings)
    )
    other = json.loads((resumed / train.TRAIN_REPORT).read_text())
    assert ok and other["validation_history"] == result["validation_history"]
    assert other["steps"] == 3 and other["best_step"] == 1
    weights = Path(train.LAST_ADAPTER_DIR) / "adapter_model.safetensors"
    assert (resumed / weights).read_bytes() == (full / weights).read_bytes()

    # Tying the starting weights throughout consumes patience from the
    # first check, including a resume with no better step yet.
    monkeypatch.setattr(feedback, "verdict", lambda *args: "pass")
    stable, ok = train.run(config(tmp_path, sft, base, name="stable", **settings))
    result = json.loads((stable / train.TRAIN_REPORT).read_text())
    assert ok and result["steps"] == 2 and result["validation_errors_reduced_by"] == 0
    assert (
        result["best_step"] == 0
        and result["best_validation_loss"] == result["initial_validation_loss"]
    )
    assert result["validation_history"][-1]["validation_loss"] < result["best_validation_loss"]
    initial = Path(train.ADAPTER_DIR) / "adapter_model.safetensors"
    assert (stable / initial).read_bytes() != (stable / weights).read_bytes()
    assert set(train.saved_adapters(stable)) == {0, 2}
    resumed, ok = train.run(
        config(tmp_path, sft, base, name="stable-resume", resume_from=str(stable), **settings)
    )
    restored = json.loads((resumed / train.TRAIN_REPORT).read_text())
    assert ok and restored["steps"] == 2 and restored["best_step"] == 0
    assert (resumed / initial).read_bytes() == (stable / initial).read_bytes()
    assert (resumed / weights).read_bytes() == (stable / weights).read_bytes()

    checks.clear()
    monkeypatch.setattr(
        feedback, "verdict", lambda *args: "pass" if len(checks) <= 4 else "wrong_answer"
    )
    worse, ok = train.run(config(tmp_path, sft, base, name="worse", **settings))
    result = json.loads((worse / train.TRAIN_REPORT).read_text())
    assert ok and result["best_step"] == 0
    assert result["validation_history"][0]["feedback"]["validation_errors"] > 0
    assert (worse / initial).read_bytes() == (stable / initial).read_bytes()


def test_action_weight_needs_valid_plan_positions(tmp_path):
    directory = tiny_sft(tmp_path / "sft", tiny_tokenizer())
    data = directory / sft_file("train")
    row = {"kind": "plan", "prompt_ids": [1], "completion_ids": [3, 4, 5]}
    data.write_text(json.dumps(row))
    assert train.load_sft(directory)[1]["train"][0].action_index is None
    with pytest.raises(train.TrainError, match="re-export"):
        train.load_sft(directory, require_actions=True)
    for position in (-1, 2, True, 0.5):
        data.write_text(json.dumps(dict(row, action_index=position)))
        with pytest.raises(train.TrainError, match="action_index"):
            train.load_sft(directory)
    data.write_text(json.dumps(dict(row, action_index=1)))
    assert train.load_sft(directory, require_actions=True)[1]["train"][0].action_index == 1
