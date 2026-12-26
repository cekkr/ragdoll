from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from ragdoll.finetune import checkpoint_eval

SECOND = 10**9


def test_validation_sample_is_fixed_and_includes_refusals():
    records = [SimpleNamespace(id=f"a{i}", trace=True, answerable=True) for i in range(20)] + [
        SimpleNamespace(id=f"r{i}", trace=True, answerable=False) for i in range(5)
    ]
    records.append(SimpleNamespace(id="untraced", trace=None, answerable=True))
    sample = checkpoint_eval.validation_sample(records, limit=8, seed=11)
    assert sample == checkpoint_eval.validation_sample(records[::-1], limit=8, seed=11)
    assert len(sample) == 8
    assert sum(not row.answerable for row in sample) == 2
    assert all(row.trace for row in sample)


def test_watcher_starts_on_next_save_and_uses_latest_at_the_deadline(tmp_path, monkeypatch):
    checkpoint = tmp_path / checkpoint_eval.CHECKPOINT
    checkpoint.touch()
    os.utime(checkpoint, ns=(100 * SECOND, 100 * SECOND))
    now = 100 * SECOND
    scores = []

    def publish_after_sleep(_seconds):
        nonlocal now
        now += 10 * SECOND
        if now in (110 * SECOND, 190 * SECOND):
            os.utime(checkpoint, ns=(now, now))

    def score_latest(_config, train_run, after, *, scratch, draw):
        assert train_run == tmp_path
        assert draw == len(scores)  # every scoring takes the next random draw
        saved = checkpoint.stat().st_mtime_ns
        assert saved > after
        scores.append((now // SECOND, saved // SECOND))
        if len(scores) == 2:
            (tmp_path / checkpoint_eval.TRAIN_REPORT).touch()
        return {"checkpoint_step": len(scores), "checkpoint_mtime_ns": saved}

    monkeypatch.setattr(checkpoint_eval.time, "time_ns", lambda: now)
    monkeypatch.setattr(checkpoint_eval.time, "sleep", publish_after_sleep)
    monkeypatch.setattr(checkpoint_eval, "score", score_latest)
    checkpoint_eval.watch(None, tmp_path, after=100 * SECOND, interval_seconds=90)
    assert scores == [(110, 110), (200, 190)]
    log = (tmp_path / checkpoint_eval.SCORES_FILE).read_text().splitlines()
    assert [json.loads(row)["scheduled_ns"] // SECOND for row in log] == [110, 200]


def test_snapshot_extracts_current_adapter_from_completed_save(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    train_run = tmp_path / "train"
    adapter = train_run / checkpoint_eval.ADAPTER_DIR
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text('{"r": 1}')
    checkpoint = train_run / checkpoint_eval.CHECKPOINT
    torch.save(
        {
            "step": 31,
            "adapter": {"weight": torch.tensor([2.0])},
            "best_adapter": {"weight": torch.tensor([1.0])},
        },
        checkpoint,
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    saved = checkpoint.stat().st_mtime_ns
    assert checkpoint_eval.checkpoint_adapter(train_run, saved, scratch) is None
    step, timestamp, peft = checkpoint_eval.checkpoint_adapter(train_run, saved - 1, scratch)
    assert (step, timestamp) == (31, saved)
    assert safetensors.load_file(peft / "adapter_model.safetensors")["weight"].item() == 2


def test_managed_scorer_refuses_a_pool_larger_than_the_split(tmp_path, monkeypatch):
    from ragdoll.config import CheckpointEvalConfig, ConfigError

    config = tmp_path / "score.toml"
    config.write_text(
        'name = "score"\nkind = "eval"\n[eval]\ndataset_dir = "."\nsplit = "validation"\n'
        "limit = 50\npool = 500\n"
    )
    monkeypatch.setattr(checkpoint_eval, "resolve_dataset", lambda settings: tmp_path)
    monkeypatch.setattr(checkpoint_eval, "load_dataset", lambda path, split: ({}, []))
    settings = CheckpointEvalConfig(config=config, scratch_dir=tmp_path)
    with (
        pytest.raises(ConfigError, match="only 0 query traces"),
        checkpoint_eval.scoring_worker(settings, tmp_path, None, started=0),
    ):
        pass


@pytest.mark.parametrize("share_gpu", [False, True])
def test_managed_scorer_sets_deadline_device_and_cleans_up(tmp_path, monkeypatch, share_gpu):
    from ragdoll.config import CheckpointEvalConfig

    config = tmp_path / "score.toml"
    model = tmp_path / "base.gguf"
    model.touch()
    (tmp_path / "convert_lora_to_gguf.py").touch()
    (tmp_path / "manifest.json").touch()
    config.write_text(
        'name = "score"\nkind = "eval"\n[inference]\ngguf_path = "base.gguf"\n'
        f"gpu_when_free = {str(share_gpu).lower()}\n"
        '[eval]\ndataset_dir = "."\nsplit = "validation"\nlimit = 2\n'
    )
    monkeypatch.setattr(checkpoint_eval.paths, "LLAMA_CPP_DIR", tmp_path)
    saved = []
    peft = SimpleNamespace(save_pretrained=saved.append)
    calls = []

    class Process:
        def __init__(self, args, *, env, **kwargs):
            if share_gpu:  # each scoring decides for itself
                assert env.get("CUDA_VISIBLE_DEVICES") == "0"
                assert "inference.n_gpu_layers=0" not in args
            else:
                assert env["CUDA_VISIBLE_DEVICES"] == env["HIP_VISIBLE_DEVICES"] == ""
                assert args[-2:] == ["--set", "inference.n_gpu_layers=0"]
            assert args[args.index("--interval-seconds") + 1] == "9000"
            assert args[args.index("--first-due-ns") + 1] == str(9100 * SECOND)
            calls.append("start")

        def poll(self):
            return None

        def terminate(self):
            calls.append("terminate")

        def wait(self, *, timeout):
            assert timeout == 10
            calls.append("wait")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(checkpoint_eval.subprocess, "Popen", Process)
    settings = CheckpointEvalConfig(config=config, every_hours=2.5, scratch_dir=tmp_path)
    with checkpoint_eval.scoring_worker(settings, tmp_path, peft, started=100):
        assert calls == ["start"]
    assert calls == ["start", "terminate", "wait"]
    assert saved == [tmp_path / checkpoint_eval.CHECKPOINT_PEFT_CONFIG]
    assert (tmp_path / checkpoint_eval.SCORING_LOG).is_file()
    assert not list(tmp_path.glob("ragdoll-score-worker-*"))


def test_scoring_also_probes_the_checkpoint(tmp_path, monkeypatch, export_sft, fake_train_run):
    """One loaded model answers the traces, then the probes, whose run the log names."""
    from ragdoll import paths
    from ragdoll.config import run_config_from_dict
    from ragdoll.finetune import exposure, probe

    sft_dir, version = export_sft("one", 1, 12)
    dataset_dir = json.loads((sft_dir / "sft.json").read_text())["dataset_dir"]
    train_run = fake_train_run("t", sft_dir, version)
    base = {"base_model_dir": str(tmp_path)}
    (train_run / checkpoint_eval.RUN_RECORD_FILE).write_text(
        json.dumps({"config": {"train": base}})
    )
    config = run_config_from_dict(
        {
            "name": "score",
            "kind": "eval",
            "eval": {
                "dataset_dir": dataset_dir,
                "split": "validation",
                "modes": ["with_context"],
                "limit": 2,
            },
            "probe": {"store": "memory", "per_slice": 2},
        }
    )
    loaded = []

    class Model:
        placement = SimpleNamespace(to_dict=lambda: {"device": "cpu"})

        def __init__(self, inference, *, seed, adapter_path):
            loaded.append(adapter_path)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        count_tokens = staticmethod(len)

        def chat(self, messages, *, grammar=None, **settings):
            return SimpleNamespace(
                text="{}" if grammar else "I do not know.",
                reasoning=None,
                prompt="",
                prompt_tokens=1,
                completion_tokens=1,
                finish_reason="stop",
                mean_logprob=None,
                min_logprob=None,
            )

    monkeypatch.setattr(checkpoint_eval, "GGUFModel", Model)
    converter = SimpleNamespace(run=lambda *args, **kwargs: None)
    monkeypatch.setattr(checkpoint_eval, "subprocess", converter)
    monkeypatch.setattr(checkpoint_eval, "checkpoint_adapter", lambda *args: (10, 5, tmp_path))
    entry = checkpoint_eval.score(config, train_run, 0, scratch=tmp_path)
    assert len(loaded) == 1 and entry["checkpoint_step"] == 10
    transcript = paths.Path(entry["transcript"])
    assert transcript == train_run / "transcripts" / "checkpoint-step-000010.md"
    text = transcript.read_text()
    assert text.count("**Question:**") == 2 and text.count("I do not know.") >= 2
    assert "**Reference answer:**" in text and "Checks: `answer_correct` no" in text
    probed = entry["probes"]
    assert probed["store_ok"] and "error" not in probed
    metrics = json.loads((paths.Path(probed["dir"]) / probe.PROBE_METRICS_FILE).read_text())
    assert metrics["selection"]["step"] == 10
    assert metrics["metrics"]["plain"]["all"]["causes"].keys() == {"format"}
    assert exposure.history(train_run, 10).spans[0].last == 10

    # Without the section nothing changes for existing configs.
    plain = checkpoint_eval.dataclasses.replace(config, probe=None, name="plain")
    assert "probes" not in checkpoint_eval.score(plain, train_run, 0, scratch=tmp_path)
