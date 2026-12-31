from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ragdoll.config import ConfigError, run_config_from_dict
from ragdoll.dataset_files import load_dataset
from ragdoll.finetune import checkpoint_choice, checkpoint_eval
from ragdoll.finetune.train import kept_adapter
from ragdoll.records import read_records, split_path


def candidate(step, loss, **right):
    return {"step": step, "validation_loss": loss, "right": right}


def test_most_right_answers_win_then_the_lower_loss():
    rows = [candidate(10, 0.03, planned=5, with_context=9), candidate(20, 0.05, planned=8)]
    assert checkpoint_choice.choose(rows) == 10
    rows.append(candidate(30, 0.09, planned=7, with_context=8))
    assert checkpoint_choice.choose(rows) == 30  # the highest loss, the most answers
    rows.append(candidate(40, 0.04, planned=6, with_context=9))
    assert checkpoint_choice.choose(rows) == 40  # a tie: the lower loss
    rows.append(candidate(50, None, planned=15))
    assert checkpoint_choice.choose(rows) == 40


@pytest.fixture
def scoring(tmp_path, monkeypatch, export_sft, fake_train_run):
    """A finished run whose step 20 answers right and whose step 10 has the lower loss."""
    sft_dir, version = export_sft("one", 1, 12)
    dataset_dir = json.loads((sft_dir / "sft.json").read_text())["dataset_dir"]
    train_run = fake_train_run(
        "t",
        sft_dir,
        version,
        validation_history=[
            {"step": 10, "validation_loss": 0.03},
            {"step": 20, "validation_loss": 0.04},
        ],
    )
    (train_run / checkpoint_eval.RUN_RECORD_FILE).write_text(
        json.dumps({"config": {"train": {"base_model_dir": str(tmp_path)}}})
    )
    for step in (10, 20):
        kept_adapter(train_run, step).mkdir(parents=True)
        (kept_adapter(train_run, step) / "adapter_config.json").write_text("{}")
    answers = {r.question: r.answer for r in read_records(split_path(dataset_dir, "validation"))}
    alive = []

    class Model:
        placement = SimpleNamespace(to_dict=lambda: {"device": "cpu"})
        count_tokens = staticmethod(len)

        def __init__(self, inference, *, seed, adapter_path):
            self.good = "step-000020" in adapter_path.read_text()

        def __enter__(self):
            assert not alive  # one loaded model at a time
            alive.append(self)
            return self

        def __exit__(self, *args):
            alive.remove(self)

        def chat(self, messages, **settings):
            question = messages[-1]["content"].rsplit("Question: ", 1)[1]
            return SimpleNamespace(
                text=answers[question] if self.good else "Something else.",
                reasoning=None,
                prompt="",
                prompt_tokens=1,
                completion_tokens=1,
                finish_reason="stop",
                mean_logprob=None,
                min_logprob=None,
            )

    monkeypatch.setattr(checkpoint_choice, "GGUFModel", Model)
    monkeypatch.setattr(
        checkpoint_choice, "convert_adapter", lambda peft, base, gguf: gguf.write_text(str(peft))
    )

    def config(**settings):
        return run_config_from_dict(
            {
                "name": "choice",
                "kind": "eval",
                "eval": {
                    "dataset_dir": dataset_dir,
                    "split": "validation",
                    "modes": ["with_context"],
                    "limit": 4,
                    **settings,
                },
            }
        )

    return config, train_run


def test_every_step_answers_the_same_questions_and_the_best_is_chosen(scoring):
    config, train_run = scoring
    run_dir, report = checkpoint_choice.run(config(), train_run)
    assert report["chosen_step"] == 20 and report["lowest_loss_step"] == 10
    assert json.loads((run_dir / checkpoint_choice.CHOICE_FILE).read_text()) == report
    asked = []
    for row in report["steps"]:
        lines = (run_dir / checkpoint_choice.predictions_file(row["step"])).read_text()
        asked.append([json.loads(line)["record_id"] for line in lines.splitlines()])
    assert asked[0] == asked[1] == report["dataset"]["record_ids"] and len(asked[0]) == 4
    first, second = report["steps"]
    assert first["right"] == {} and second["right"] == {"with_context": 4}
    assert sum(r["gained"] for r in second["against_lowest_loss"] if r["source"] == "all") == 4
    text = checkpoint_choice.format_report(report)
    assert "(chosen)" in text and "step 20 against step 10 (lowest loss)" in text


def test_selected_initial_is_available_without_original_warm_start(scoring):
    config, train_run = scoring
    metadata = train_run / checkpoint_choice.TRAIN_REPORT
    report = json.loads(metadata.read_text())
    report.update(best_step=0, initial_validation_loss=0.07)
    metadata.write_text(json.dumps(report))
    initial = train_run / "adapter"
    initial.mkdir()
    (initial / "adapter_config.json").write_text("{}")
    _, choice = checkpoint_choice.run(config(), train_run, include_initial=True)
    assert [row["step"] for row in choice["steps"]] == [0, 10, 20]
    assert choice["steps"][0]["validation_loss"] == 0.07
    assert choice["include_initial"] and choice["chosen_step"] == 20


def test_choice_refuses_what_it_cannot_compare(scoring, tmp_path):
    config, train_run = scoring
    with pytest.raises(ConfigError, match="with_context and planned"):
        checkpoint_choice.run(config(modes=["closed_book"]), train_run)
    with pytest.raises(ConfigError, match="validation"):
        checkpoint_choice.run(config(split="test"), train_run)
    with pytest.raises(checkpoint_choice.ChoiceError, match="not a finished"):
        checkpoint_choice.run(config(), tmp_path)
    with pytest.raises(checkpoint_choice.ChoiceError, match=r"step \[15\], only \[10, 20\]"):
        checkpoint_choice.run(config(), train_run, steps=[10, 15])
    with pytest.raises(checkpoint_choice.ChoiceError, match="keep_adapters"):
        checkpoint_choice.run(config(), train_run, steps=[10])


def test_choice_scores_the_ordered_fixed_panel_without_a_limit(scoring, tmp_path):
    config, train_run = scoring
    settings = config()
    dataset = settings.eval.dataset_dir
    manifest, records = load_dataset(dataset, "validation")
    selected = [r for r in records if r.trace][:3][::-1]
    panel = Path(tmp_path) / "panel.json"
    panel.write_text(
        json.dumps(
            {
                "version": 1,
                "dataset_version": manifest["dataset_version"],
                "validation_sha256": hashlib.sha256(
                    split_path(dataset, "validation").read_bytes()
                ).hexdigest(),
                "questions": [{"id": r.id, "question": r.question} for r in selected],
            }
        )
    )
    settings = replace(settings, eval=replace(settings.eval, validation_panel=panel, limit=None))
    run_dir, report = checkpoint_choice.run(settings, train_run)
    assert len(selected) == report["dataset"]["sample"]["size"] == 3
    expected = [r.id for r in selected]
    assert report["dataset"]["record_ids"] == expected
    for step in (10, 20):
        lines = (run_dir / checkpoint_choice.predictions_file(step)).read_text().splitlines()
        assert [json.loads(line)["record_id"] for line in lines] == expected


def test_choose_logged_snapshots_before_completion_and_require_evidence(scoring):
    config, train_run = scoring
    (train_run / checkpoint_choice.TRAIN_REPORT).unlink()
    for step in (10, 20, 30, 40):
        path = kept_adapter(train_run, step)
        path.mkdir(exist_ok=True)
        (path / "adapter_config.json").write_text("{}")
        if step != 30:
            (path / "adapter_model.safetensors").write_bytes(b"fixture")
    (train_run / checkpoint_choice.TRAIN_LOG).write_text(
        '{"step":10,"validation_loss":0.03}\n{"step":20,"validation_loss":0.05}\n'
        '{"step":30,"validation_loss":0.01}\n{"step":40,"validation_loss":'
    )
    _, report = checkpoint_choice.run(config(), train_run, grounded=True)
    assert report["grounded"] and report["chosen_step"] == 20
    assert report["lowest_loss_step"] == 10
    assert [r["step"] for r in report["steps"]] == [10, 20]
    assert "grounded" in checkpoint_choice.format_report(report)


def test_grounded_pairs_register_loss_even_when_answer_key_matches():
    def row(complete):
        return {
            "mode": "planned",
            "record_id": "sy.example",
            "score": {"answer_correct": True, "grounded_correct": complete},
        }

    assert checkpoint_choice.paired([row(True)], [row(False)])[0]["lost"] == 0
    assert checkpoint_choice.paired([row(True)], [row(False)], grounded=True)[0]["lost"] == 1


def test_include_initial_retains_warm_start_on_a_tie(scoring):
    from ragdoll.finetune.exposure import TRAIN_DATA, TRAIN_DATA_VERSION

    config, train_run = scoring
    path = kept_adapter(train_run, 20)
    (train_run / TRAIN_DATA).write_text(
        json.dumps({"version": TRAIN_DATA_VERSION, "warm_start": {"adapter": str(path)}})
    )
    _, report = checkpoint_choice.run(config(), train_run, steps=[20], include_initial=True)
    assert report["chosen_step"] == 0 and report["lowest_loss_step"] == 20
    assert "warm start" in checkpoint_choice.format_report(report)
