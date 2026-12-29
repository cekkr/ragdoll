from __future__ import annotations

import json

import pytest

from ragdoll import paths
from ragdoll.config import QuestionsConfig, load_run_config, run_config_from_dict
from ragdoll.context import NOT_IN_CONTEXT
from ragdoll.dataset import build
from ragdoll.dataset.questions import QuestionError, question_records
from ragdoll.finetune.metrics import RETRIEVED, score_answer
from ragdoll.records import read_records, split_path

CONFIG = paths.REPO_ROOT / "configs" / "peter-pan-dataset.toml"
TEXT = """\
Chapter 1. Morning

Ada was captain of the boat. She had seven ropes.

Chapter 2. Evening

Now “Bo” was captain of the boat.
"""
ROW = {
    "id": "q1",
    "split": "test",
    "kind": "change",
    "question": "Who was captain first, and who later?",
    "answer": "Ada was captain first, later Bo.",
    "keys": [["Ada"], ["Bo", "Bobo"]],
    "evidence": ["Ada was captain", 'Now "Bo" was captain'],
}
NONE = {**ROW, "id": "q2", "kind": "none", "question": "What did the boat cost?", "answer": "-"}
NONE.update(keys=[], evidence=[])


def settings(tmp_path, *rows):
    (tmp_path / "boat.txt").write_text(TEXT)
    (tmp_path / "q.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return QuestionsConfig(
        path=tmp_path / "q.jsonl",
        document=tmp_path / "boat.txt",
        document_licence="CC0-1.0",
        licence="Apache-2.0",
    )


def test_quotes_become_gold_passages(tmp_path):
    (change, none), summary, kg = question_records(
        settings(tmp_path, ROW, NONE), distractors=2, seed=1
    )
    assert change.citations == ("doc-boat.c001", "doc-boat.c002")
    assert change.answer.startswith(ROW["answer"]) and "[doc-boat.c002]" in change.answer
    assert change.answer_keys == ("Ada", "Bo") and change.report_group() == "change"
    assert change.provenance.params["places"][1] == "Chapter 2. Evening, line 7"
    assert change.provenance.licence == "Apache-2.0 AND CC0-1.0"
    assert (none.task_type, none.answer, none.citations) == ("not_in_graph", NOT_IN_CONTEXT, ())
    assert (summary["records"], kg.id) == (2, "documents")
    # Another accepted form of a key counts as equivalent, not as an exact match.
    score = score_answer(
        change, "Ada, then Bobo. [doc-boat.c001]", mode=RETRIEVED, context=change.context
    )
    assert score.answer_equivalent


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"evidence": ["Cy was captain"]}, "not in the document"),
        ({"evidence": ["captain of the boat"]}, "more than once"),
        ({"keys": [["Cy"]]}, "holds none of"),
        ({"evidence": []}, "evidence is required"),
        ({"split": "train"}, "unknown split"),
        ({"extra": 1}, "exactly the fields"),
    ],
)
def test_bad_questions_stop_the_build(tmp_path, change, message):
    with pytest.raises(QuestionError, match=message):
        question_records(settings(tmp_path, {**ROW, **change}), distractors=0, seed=1)


def test_the_book_questions_build(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    dataset_dir, ok = build.build(load_run_config(CONFIG))
    assert ok
    test = list(read_records(split_path(dataset_dir, "test")))
    dev = list(read_records(split_path(dataset_dir, "validation")))
    assert (len(test), len(dev)) == (500, 24)
    assert not list(read_records(split_path(dataset_dir, "train")))
    kinds = {r.report_group() for r in test}
    assert kinds == {"fact", "explain", "state", "change", "order", "infer", "none"}
    assert {r.report_group() for r in dev} == kinds
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    assert manifest["formats"]["context"] == 2


def test_questions_exclude_another_graph(tmp_path):
    with pytest.raises(ValueError, match="excludes kg_path"):
        run_config_from_dict(
            {
                "name": "x",
                "kind": "dataset",
                "dataset": {
                    "allowed_licences": ["x"],
                    "kg_path": "a.json",
                    "questions": {
                        "path": "q",
                        "document": "d",
                        "document_licence": "x",
                        "licence": "x",
                    },
                },
            }
        )
