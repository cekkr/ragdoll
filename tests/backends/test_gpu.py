from __future__ import annotations

from types import SimpleNamespace

import pytest

from ragdoll.backends import gguf, gpu
from ragdoll.backends.gpu import GIB, GPUState
from ragdoll.config import ConfigError, InferenceConfig

AUTO = InferenceConfig(gpu_when_free=True)  # needs weights + 1 GiB overhead + 2 GiB reserve
WEIGHTS = 5 * GIB


@pytest.fixture(autouse=True)
def linux_with_visible_gpu(monkeypatch):
    monkeypatch.setattr(gpu.platform, "system", lambda: "Linux")
    for name in gpu.VISIBILITY_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def state(free=16.0, busy=0):
    return GPUState(round(free * GIB), 16 * GIB, busy)


def place(*readings, config=AUTO):
    """Placement for these consecutive readings; the last one repeats."""
    left = list(readings)
    return gpu.place(
        config,
        WEIGHTS,
        read=lambda: [left.pop(0) if len(left) > 1 else left[0]],
        sleep=lambda seconds: None,
    )


def test_gpu_needs_room_for_the_model_and_the_reserve():
    assert place(state(free=8.0)).device == "gpu"
    refused = place(state(free=7.9))
    assert refused.device == "cpu"
    assert "7.9 GiB free, 8.0 needed" in refused.reason
    smaller_reserve = InferenceConfig(gpu_when_free=True, gpu_reserve_gib=1.5)
    assert place(state(free=7.9), config=smaller_reserve).device == "gpu"


def test_gpu_that_fills_up_during_the_check_is_refused():
    assert place(state(), state(), state(free=3)).device == "cpu"


def test_busy_gpu_is_refused_but_one_spike_or_pause_does_not_decide():
    assert place(state(busy=100)).device == "cpu"
    assert place(state(busy=100), state(busy=0)).device == "gpu"
    # Training that pauses while the check starts is still busy on average.
    assert place(state(busy=0), state(busy=100)).device == "cpu"
    ignore_load = InferenceConfig(gpu_when_free=True, gpu_max_busy=100)
    assert place(state(busy=100), config=ignore_load).device == "gpu"


@pytest.mark.parametrize("states", [[], [state(), state()]])
def test_unknown_or_several_gpus_mean_the_cpu(states):
    assert gpu.place(AUTO, WEIGHTS, read=lambda: states).device == "cpu"


def test_hidden_gpu_is_not_even_read(monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    assert gpu.place(AUTO, WEIGHTS, read=lambda: pytest.fail("read")).device == "cpu"


def test_apple_silicon_always_uses_the_gpu(monkeypatch):
    monkeypatch.setattr(gpu.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(gpu.platform, "machine", lambda: "arm64")
    assert gpu.place(AUTO, WEIGHTS, read=lambda: pytest.fail("read")).device == "gpu"


def test_amd_state_from_sysfs(tmp_path):
    def card(name, **files):
        (tmp_path / name / "device").mkdir(parents=True)
        for file, value in files.items():
            (tmp_path / name / "device" / file).write_text(f"{value}\n")

    values = {"mem_info_vram_total": 1000, "mem_info_vram_used": 400, "gpu_busy_percent": 7}
    card("card1", **values)
    card("card1-DP-1", **values)  # a connector of the same card
    card("card0", gpu_busy_percent=3)  # another driver: no memory files
    assert gpu.amd_gpus(tmp_path) == [GPUState(600, 1000, 7)]


def test_nvidia_state(monkeypatch):
    def smi(output):
        monkeypatch.setattr(
            gpu.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=output)
        )
        return gpu.nvidia_gpus()

    assert smi("1024, 8192, 12\n") == [GPUState(GIB, 8 * GIB, 12)]
    assert smi("[N/A], [N/A], 0\n") == []

    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(gpu.subprocess, "run", missing)
    assert gpu.nvidia_gpus() == []


def test_config_checks():
    with pytest.raises(ConfigError, match="n_gpu_layers other than 0"):
        InferenceConfig(gpu_when_free=True, n_gpu_layers=0)
    with pytest.raises(ConfigError, match="gpu_reserve_gib"):
        InferenceConfig(gpu_reserve_gib=-1)
    with pytest.raises(ConfigError, match="gpu_max_busy"):
        InferenceConfig(gpu_max_busy=101)


@pytest.fixture
def loads(monkeypatch):
    """Record how llama.cpp is asked to load; ``fail_on_gpu`` makes GPU loads fail."""
    calls = SimpleNamespace(made=[], fail_on_gpu=False)

    class Llama:
        def __init__(self, **kwargs):
            self.metadata = {"tokenizer.chat_template": "{{ messages }}"}
            calls.made.append(kwargs)
            if calls.fail_on_gpu and kwargs["n_gpu_layers"] != 0:
                raise ValueError("Failed to create llama_context")

        def token_eos(self):
            return -1

        token_bos = token_eos

        def close(self):
            pass

    pytest.importorskip("llama_cpp")
    fake = SimpleNamespace(Llama=Llama, llama_supports_gpu_offload=lambda: True)
    monkeypatch.setattr(gguf, "import_llama_cpp", lambda: fake)
    return calls


def load(tmp_path, **settings):
    path = tmp_path / "m.gguf"
    path.write_bytes(b"GGUF")
    with gguf.GGUFModel(InferenceConfig(gguf_path=path, **settings)) as model:
        return model.placement


def test_model_follows_the_placement(loads, tmp_path, monkeypatch):
    for device, layers in (("gpu", -1), ("cpu", 0)):
        monkeypatch.setattr(gguf, "place", lambda *args, d=device: gpu.Placement(d, "test"))
        assert load(tmp_path, gpu_when_free=True).device == device
        assert loads.made[-1]["n_gpu_layers"] == layers


def test_cpu_load_leaves_the_gpu_alone(loads, tmp_path):
    assert load(tmp_path, n_gpu_layers=0).device == "cpu"
    assert loads.made[-1]["offload_kqv"] is loads.made[-1]["op_offload"] is False
    assert load(tmp_path).device == "gpu"
    assert "op_offload" not in loads.made[-1]


def test_failed_gpu_load_falls_back_only_when_automatic(loads, tmp_path, monkeypatch):
    monkeypatch.setattr(gguf, "place", lambda *args: gpu.Placement("gpu", "test"))
    loads.fail_on_gpu = True
    placement = load(tmp_path, gpu_when_free=True)
    assert placement.device == "cpu"
    assert "Failed to create llama_context" in placement.reason
    assert [call["n_gpu_layers"] for call in loads.made] == [-1, 0]
    with pytest.raises(ValueError, match="llama_context"):
        load(tmp_path)
