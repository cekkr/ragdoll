"""Is there room on the GPU for a GGUF model right now?

``[inference] gpu_when_free`` asks this once, when the model is loaded: the
model goes on the GPU only if its weights, context and buffers fit in the free
memory with ``gpu_reserve_gib`` to spare and the GPU is not busy with other
work (``gpu_max_busy``); otherwise it runs on the CPU. The memory left over is
for whoever already uses the GPU: a training run's use grows with its longest
example, and running out of memory would end the training, not the scoring.

Reading the state starts no GPU runtime and allocates nothing: amdgpu files in
sysfs on Linux, ``nvidia-smi`` for NVIDIA. On Apple Silicon the GPU shares the
main memory, so there is nothing to save by staying on the CPU. A GPU that
cannot be read, a hidden one, and machines with several GPUs (which one
llama.cpp would fill is not known here) all mean the CPU.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ragdoll.config import InferenceConfig

GIB = 2**30

#: Context and compute buffers on top of the weights. Measured on the reference
#: model (ROCm, n_ctx 8192): 0.65 GiB.
OVERHEAD_BYTES = GIB

#: The load is averaged over this many readings: a training run pauses briefly
#: between steps and while it saves.
BUSY_READINGS = 10
BUSY_INTERVAL_SECONDS = 0.5

DRM_DIR = Path("/sys/class/drm")
VISIBILITY_VARIABLES = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


@dataclass(frozen=True)
class GPUState:
    """One GPU's memory and load at one moment."""

    free_bytes: int
    total_bytes: int
    busy_percent: int


@dataclass(frozen=True)
class Placement:
    """Where a model runs and why; recorded with evaluation results."""

    device: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {"device": self.device, "reason": self.reason}


def amd_gpus(drm: Path = DRM_DIR) -> list[GPUState]:
    states = []
    for card in sorted(drm.glob("card*")):
        if not re.fullmatch(r"card\d+", card.name):  # connectors: card1-DP-1
            continue
        try:
            total, used, busy = (
                int((card / "device" / name).read_text())
                for name in ("mem_info_vram_total", "mem_info_vram_used", "gpu_busy_percent")
            )
        except (OSError, ValueError):
            continue
        states.append(GPUState(total - used, total, busy))
    return states


def nvidia_gpus() -> list[GPUState]:
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    states = []
    for line in output.splitlines():
        try:
            free, total, busy = (int(value) for value in line.split(","))
        except ValueError:  # "[N/A]" on GPUs that do not report a value
            continue
        states.append(GPUState(free * 2**20, total * 2**20, busy))
    return states


def read_gpus() -> list[GPUState]:
    """Every AMD and NVIDIA GPU that reports its memory and load."""
    return amd_gpus() + nvidia_gpus()


def place(
    config: InferenceConfig,
    weights_bytes: int,
    *,
    read: Callable[[], list[GPUState]] = read_gpus,
    sleep: Callable[[float], None] = time.sleep,
) -> Placement:
    """GPU or CPU for a model of ``weights_bytes`` (adapter included)."""
    if any(os.environ.get(name) in ("", "-1") for name in VISIBILITY_VARIABLES):
        return Placement("cpu", "the GPU is hidden from this process")
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return Placement("gpu", "the GPU shares the main memory")
    states = read()
    if len(states) != 1:
        found = f"{len(states)} GPUs found" if states else "no readable GPU found"
        return Placement("cpu", found)
    needed = weights_bytes + OVERHEAD_BYTES + round(config.gpu_reserve_gib * GIB)
    readings = states
    for _ in range(BUSY_READINGS - 1):
        if readings[-1].free_bytes < needed:
            break
        sleep(BUSY_INTERVAL_SECONDS)
        current = read()
        if len(current) != 1:
            return Placement("cpu", "the GPU stopped reporting its state")
        readings = readings + current
    free = min(state.free_bytes for state in readings)
    memory = f"{free / GIB:.1f} GiB free, {needed / GIB:.1f} needed"
    if free < needed:
        return Placement("cpu", memory)
    busy = round(sum(state.busy_percent for state in readings) / len(readings))
    return Placement("gpu" if busy <= config.gpu_max_busy else "cpu", f"{memory}, {busy}% busy")
