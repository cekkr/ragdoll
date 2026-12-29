"""Spend free GPU memory on fewer recomputed layers (``[train] keep_activations``).

Gradient checkpointing runs every decoder layer's forward pass twice: once to get
the loss and again during the backward pass. It is needed for the longest
examples only, but it costs about a third of the training time for all of them.
:class:`Keeper` decides for each forward pass which layers may keep their
activations instead: it measures once how many bytes a token takes in each layer,
estimates what the pass needs without keeping anything, and fills the memory that
is left, cheapest layers first.

Speed and memory only: a kept layer and a recomputed one give the same
gradients, dropout included (``checkpoint`` replays the random state). If the
estimate was too high and the GPU runs out of memory, the optimizer step starts
again from the same random state with half the memory (:meth:`Keeper.back_off`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ragdoll.backends.gpu import GIB, amd_gpus

#: Tokens of the measuring pass: one chunk of the linear-attention layers, which pad to it.
CHUNK = 64
#: Working memory of a pass in units of its most expensive layer: the one being
#: recomputed and the gradients flowing through it.
WORKING_LAYERS = 2
#: Bytes per vocabulary entry and scored token: BF16 scores, their float copy, the
#: log-softmax and its gradient.
SCORE_BYTES = 16
#: Below this share of the free memory, stop trying.
MIN_SHARE = 0.1


def random_state(device: str) -> dict[str, Any]:
    """PyTorch's random state on the CPU and on ``device``."""
    import torch

    state = {"cpu": torch.get_rng_state()}
    if device != "cpu":
        state[device] = getattr(torch, device).get_rng_state()
    return state


def restore_random_state(state: dict[str, Any]) -> None:
    import torch

    for device, value in state.items():
        (torch if device == "cpu" else getattr(torch, device)).set_rng_state(value)


def free_memory(device: str) -> int | None:
    """Bytes this process can still allocate; ``None`` where that is not known (CPU, MPS)."""
    if device != "cuda":
        return None
    import torch

    free = torch.cuda.mem_get_info()[0]
    # Some ROCm versions count only the calling process: believe the driver if it says less.
    states = amd_gpus()
    if len(states) == 1:
        free = min(free, states[0].free_bytes)
    return free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()


def layer_bytes(model: Any, device: str) -> list[tuple[Any, int]]:
    """Each checkpointable layer the language model runs, with the bytes per token it saves
    for the backward pass. Leaves weights, gradients and the random state untouched."""
    import torch
    from transformers.modeling_layers import GradientCheckpointingLayer

    layers = [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]
    weights = {p.untyped_storage().data_ptr() for p in model.parameters()}
    measured: list[tuple[Any, int]] = []
    # Storages of the layer being run. Held until it ends, so no address is used twice.
    saved: dict[int, Any] = {}

    def pack(tensor: Any) -> None:
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in weights:
            saved[storage.data_ptr()] = storage

    def start(*_: Any) -> None:
        saved.clear()

    def end(layer: Any, *_: Any) -> None:
        measured.append((layer, sum(s.nbytes() for s in saved.values()) // CHUNK))
        saved.clear()

    before = random_state(device)
    flags = [layer.gradient_checkpointing for layer in layers]
    hooks = [m.register_forward_pre_hook(start) for m in layers]
    hooks += [m.register_forward_hook(end) for m in layers]
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    try:
        for layer in layers:
            layer.gradient_checkpointing = False
        ids = torch.zeros((1, CHUNK), dtype=torch.long, device=device)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda _: None):
            base.model(input_ids=ids)
    finally:
        for hook in hooks:
            hook.remove()
        for layer, flag in zip(layers, flags, strict=True):
            layer.gradient_checkpointing = flag
        restore_random_state(before)
    return measured


@dataclass
class Keeper:
    """Chooses the layers that keep their activations, pass by pass."""

    device: str
    #: Layer and bytes per token, cheapest first.
    layers: list[tuple[Any, int]]
    #: Bytes per token of a recomputed layer's input, which is always kept.
    input_bytes: int
    vocabulary: int
    #: Bytes of one copy of the trainable weights (gradients, each AdamW state).
    trainable_bytes: int
    reserve_bytes: int
    share: float = 1.0
    budget: int = 0
    retries: int = 0
    #: Layers times tokens kept, and of all passes.
    kept: int = 0
    seen: int = 0
    last: int = field(default=0, repr=False)

    @classmethod
    def create(cls, model: Any, device: str, reserve_gib: float) -> Keeper | None:
        """``None`` where free memory cannot be read."""
        if free_memory(device) is None:
            return None
        text = model.config.get_text_config()
        trainable = [p for p in model.parameters() if p.requires_grad]
        return cls(
            device=device,
            layers=sorted(layer_bytes(model, device), key=lambda pair: pair[1]),
            input_bytes=text.hidden_size * 2,
            vocabulary=text.vocab_size,
            trainable_bytes=sum(p.numel() * p.element_size() for p in trainable),
            reserve_bytes=round(reserve_gib * GIB),
        )

    def start_step(self, optimizer: Any) -> None:
        """Read the free memory before the first pass of an optimizer step."""
        free = free_memory(self.device) or 0
        # Gradients come with the first pass, AdamW's two states with the first step.
        coming = self.trainable_bytes * (1 if optimizer.state else 3)
        self.budget = round(max(0, free - coming - self.reserve_bytes) * self.share)
        self.last = 0

    def choose(self, tokens: int, scored: int) -> int:
        """How many of ``layers`` a pass of ``tokens`` (padding included) can keep."""
        tokens = -(-tokens // CHUNK) * CHUNK
        most = max((size for _, size in self.layers), default=0)
        left = self.budget - scored * self.vocabulary * SCORE_BYTES
        left -= tokens * (WORKING_LAYERS * most + len(self.layers) * self.input_bytes)
        for count, (_, size) in enumerate(self.layers):
            left -= tokens * size
            if left < 0:
                return count
        return len(self.layers)

    def prepare(self, tokens: int, scored: int) -> None:
        """Set which layers the next forward pass recomputes."""
        count = self.choose(tokens, scored)
        for i, (layer, _) in enumerate(self.layers):
            layer.gradient_checkpointing = i >= count
        self.last = max(self.last, count)
        self.kept += count * tokens
        self.seen += len(self.layers) * tokens

    def back_off(self) -> bool:
        """After running out of memory: halve the share. False if nothing was kept anyway."""
        if not self.last:
            return False
        self.retries += 1
        self.share = self.share / 2 if self.share / 2 >= MIN_SHARE else 0.0
        return True

    def summary(self) -> dict[str, Any]:
        return {
            "layers": len(self.layers),
            "bytes_per_token": sum(size for _, size in self.layers),
            "budget_bytes": self.budget,
            "kept_share": round(self.kept / max(1, self.seen), 4),
            "out_of_memory_retries": self.retries,
            "memory_share": self.share,
        }
