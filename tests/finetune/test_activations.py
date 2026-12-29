"""Keeping activations changes speed and memory, never the training (tiny random model).

Skipped unless torch, transformers (with qwen3_5) and peft are installed (the ``ml`` extra).
"""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
    pytest.skip("transformers without qwen3_5", allow_module_level=True)

from test_train import config, tiny_base, tiny_sft

from ragdoll import paths
from ragdoll.config import ConfigError, TrainConfig
from ragdoll.finetune import activations, train

SETTINGS = TrainConfig(sft_run="t", lora_r=4, lora_alpha=8, lora_dropout=0.2, max_grad_norm=1e9)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return tiny_base(tmp_path_factory.mktemp("activations") / "base")


@pytest.fixture
def memory(monkeypatch):
    """Free GPU memory as the keeper reads it, on the CPU."""
    state = SimpleNamespace(free=2**40)
    monkeypatch.setattr(activations, "free_memory", lambda device: state.free)
    return state


def lora_model(base):
    model = train.load_base(base, SETTINGS, "cpu")
    model, _ = train.add_lora(model, SETTINGS, 3)
    return model.train()


def batch():
    generator = torch.Generator().manual_seed(3)

    def ids(n):
        return torch.randint(4, 22, (n,), generator=generator).tolist()

    return [train.Example(ids(p), ids(c), str(p)) for p, c in ((5, 3), (70, 9), (130, 1))]


def step(base, keep=None, sabotage=None):
    """One optimizer step; returns its loss, what the log saw, the new weights and the keeper."""
    model = lora_model(base)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=1.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
    keeper = None
    if keep is not None:
        keeper = activations.Keeper.create(model, "cpu", 0)
        choose = keeper.choose
        keeper.choose = lambda tokens, scored: min(keep, choose(tokens, scored))
    if sabotage is not None:
        sabotage(model, keeper)
    torch.manual_seed(11)
    seen = []
    loss = train.optimizer_step(model, batch(), optimizer, scheduler, SETTINGS, "cpu", seen, keeper)
    weights = torch.cat([p.detach().flatten() for p in parameters])
    return loss, [(s.example.key, s.loss, s.predicted) for s in seen], weights, keeper


def test_kept_and_recomputed_layers_train_identically(base, memory):
    loss, seen, weights, _ = step(base)
    for keep in (0, 1, 4):
        other = step(base, keep)
        assert other[0] == loss and other[1] == seen
        assert torch.equal(other[2], weights)
        assert other[3].summary()["kept_share"] == keep / 4
        assert other[3].summary()["out_of_memory_retries"] == 0


def test_running_out_of_memory_repeats_the_step_with_less(base, memory):
    calls = []

    def fail_once(model, keeper):
        def hook(*_):
            calls.append(keeper.share)
            if len(calls) == 2:  # the first example has already left gradients
                raise torch.OutOfMemoryError("test")

        keeper.layers[0][0].register_forward_pre_hook(hook)

    expected = step(base)
    result = step(base, 4, fail_once)
    assert result[0] == expected[0] and result[1] == expected[1]
    assert torch.equal(result[2], expected[2])
    assert calls == [1.0, 1.0, 0.5, 0.5, 0.5]
    assert result[3].retries == 1

    def always(model, keeper):
        def hook(*_):
            raise torch.OutOfMemoryError("test")

        keeper.layers[0][0].register_forward_pre_hook(hook)
        always.keeper = keeper

    # Down to recomputing everything, then the error is real.
    with pytest.raises(torch.OutOfMemoryError):
        step(base, 4, always)
    assert always.keeper.share == 0 and always.keeper.last == 0


def test_measuring_layers_leaves_no_trace(base, memory):
    model = lora_model(base)
    before = torch.get_rng_state()
    measured = activations.layer_bytes(model, "cpu")
    assert torch.equal(torch.get_rng_state(), before)
    # The four language layers in order, not the vision tower.
    text = model.get_base_model().model.language_model
    assert [layer for layer, _ in measured] == list(text.layers)
    assert all(size > 0 for _, size in measured)
    assert all(layer.gradient_checkpointing for layer, _ in measured)
    assert not any(layer._forward_hooks or layer._forward_pre_hooks for layer, _ in measured)
    assert all(p.grad is None for p in model.parameters())


def test_layers_fill_the_free_memory_cheapest_first(memory):
    layers = [SimpleNamespace(gradient_checkpointing=True) for _ in range(3)]
    keeper = activations.Keeper("cpu", list(zip(layers, (100, 200, 200), strict=True)), 10, 5, 7, 3)
    optimizer = SimpleNamespace(state={})
    fixed = 64 * (2 * 200 + 3 * 10) + 2 * 5 * activations.SCORE_BYTES
    memory.free = 3 * 7 + 3 + fixed + 64 * 300  # gradients and AdamW states are still to come
    keeper.start_step(optimizer)
    assert keeper.choose(64, 2) == 2
    assert keeper.choose(64, 3) == 1  # more scored tokens
    assert keeper.choose(65, 2) == 0  # a second chunk
    keeper.prepare(10, 2)
    assert [layer.gradient_checkpointing for layer in layers] == [False, False, True]
    optimizer.state = {"seen": 1}
    keeper.start_step(optimizer)
    assert keeper.budget == fixed + 64 * 300 + 2 * 7
    memory.free = 0
    keeper.start_step(optimizer)
    assert keeper.choose(1, 1) == 0
    assert not keeper.back_off()  # nothing kept: there is nothing to give back


def test_free_memory_believes_the_lower_reading(monkeypatch):
    assert activations.free_memory("cpu") is None
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (900, 1000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 50)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 20)
    card = SimpleNamespace(free_bytes=400)
    for cards, free in (([], 930), ([card], 430), ([card, card], 930)):
        monkeypatch.setattr(activations, "amd_gpus", lambda cards=cards: cards)
        assert activations.free_memory("cuda") == free


def test_runs_with_and_without_kept_activations_match(base, memory, tmp_path, monkeypatch):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    monkeypatch.setattr(train, "reset_training_database", lambda port, run_dir: {})
    sft = tiny_sft(tmp_path / "sft", transformers.AutoTokenizer.from_pretrained(str(base)))
    common = {"gradient_checkpointing": True, "lora_dropout": 0.2, "max_steps": 3}
    runs = {}
    for keep in (True, False):
        settings = config(tmp_path, sft, base, name=f"k{keep}", keep_activations=keep, **common)
        runs[keep], ok = train.run(settings)
        assert ok
    weights = [run / train.LAST_ADAPTER_DIR / "adapter_model.safetensors" for run in runs.values()]
    assert weights[0].read_bytes() == weights[1].read_bytes()
    reports = {k: json.loads((run / train.TRAIN_REPORT).read_text()) for k, run in runs.items()}
    assert reports[True]["kept_activations"]["kept_share"] == 1.0
    assert reports[False]["kept_activations"] is None

    run_dir, ok = train.run(config(tmp_path, sft, base, name="check", **common), check=True)
    kept = json.loads((run_dir / train.CHECK_REPORT).read_text())["kept_activations"]
    assert ok and kept["batch"]["kept_share"] == 1.0
    assert kept["seconds_keeping"] >= 0 and kept["seconds_recomputing"] >= 0
    with pytest.raises(ConfigError, match="gpu_reserve_gib"):
        config(tmp_path, sft, base, gpu_reserve_gib=-1.0)


def test_checkpoints_are_written_beside_the_training(tmp_path, monkeypatch):
    path = tmp_path / train.CHECKPOINT
    weight = torch.ones(3)
    release, save = threading.Event(), train.save_checkpoint

    def slow(target, state):
        assert release.wait(10)
        save(target, state)

    monkeypatch.setattr(train, "save_checkpoint", slow)
    with train.CheckpointWriter(path) as writer:
        state = {"optimizer": {"state": [weight], "step": 1}}
        writer.save(state, "cpu", ready={"adapter": None})
        assert not path.exists()  # training goes on, and changes the weights
        weight.zero_()
        state["optimizer"]["step"] = 2
        release.set()
    stored = torch.load(path, weights_only=True)
    assert stored["optimizer"]["step"] == 1 and stored["adapter"] is None
    assert torch.equal(stored["optimizer"]["state"][0], torch.ones(3))
    assert set(stored["rng"]) == {"cpu"}

    def broken(target, state):
        raise OSError("disk full")

    monkeypatch.setattr(train, "save_checkpoint", broken)
    with pytest.raises(OSError, match="disk full"), train.CheckpointWriter(path) as writer:
        writer.save(state, "cpu", ready={})
    assert torch.load(path, weights_only=True)["optimizer"]["step"] == 1  # the old one stays
