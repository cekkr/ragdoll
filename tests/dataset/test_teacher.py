from __future__ import annotations

import dataclasses
import json
import re
import shutil

import pytest

from ragdoll import paths
from ragdoll.backends.gguf import Completion
from ragdoll.config import (
    ConfigError,
    ImportConfig,
    TeacherConfig,
    WorldsConfig,
    run_config_from_dict,
)
from ragdoll.dataset import teacher
from ragdoll.dataset.importers import import_records
from ragdoll.dataset.worlds import generate_worlds_records

SAMPLE = paths.REPO_ROOT / "tests" / "data" / "musique-sample.jsonl"
SETTINGS = TeacherConfig(dataset_run="x")


def world_record(pattern="chain"):
    return next(
        r
        for r in generate_worlds_records(WorldsConfig(count=1), seed=2)
        if r.trace is not None and r.trace.pattern == pattern
    )


def musique_record():
    return import_records(ImportConfig(format="musique", path=SAMPLE))[0][0]


def scripted(*replies):
    queue = list(replies)

    def chat(messages, temperature=0.0):
        text = queue.pop(0)
        return Completion(text, None, text, messages[-1]["content"], 10, 5, "stop")

    return chat


def test_kinds():
    assert teacher.kind_of(world_record()) == "question"
    assert teacher.kind_of(musique_record()) == "answer"


def test_question_checks():
    record = world_record()
    names = [e.name for e in record.trace.graph.entities if e.name in record.question]
    assert names
    name = names[0]
    good = f"Could you tell me about {name} — {record.question.rstrip('?.')}?"
    assert teacher.check_question(record, record.question) == ["unchanged"]
    problems = teacher.check_question(record, record.question.replace(name, "Someone Else"))
    assert any("names changed" in p for p in problems)
    assert any("words or numbers" in p for p in problems)
    assert any("one question" in p for p in teacher.check_question(record, good + " And?"))
    leak = f"{record.question.rstrip('?.')} — is it {record.answer_keys[0]}?"
    assert any("answer in the question" in p for p in teacher.check_question(record, leak))


def test_question_checks_keep_numbers():
    record = world_record("procedure")  # the reading in the question selects the branch
    reading = re.search(r"reads (\d+)", record.question).group(1)
    dropped = record.question.replace(f"reads {reading}", "reads")
    assert any("numbers changed or lost" in p for p in teacher.check_question(record, dropped))


def test_answer_checks():
    record = musique_record()  # Mirela Dovan designed the Halvor Bridge; she was born in Carvo
    good = (
        "Carvo: the Halvor Bridge was designed by Mirela Dovan [c00], who was born in Carvo [c02]."
    )
    assert teacher.check_answer(record, good) == []
    invented = good.replace("who was born", "a Danish engineer born")
    assert any("not in the question" in p for p in teacher.check_answer(record, invented))
    assert any("citations" in p for p in teacher.check_answer(record, good.replace("[c02]", "")))
    no_key = good.replace("Carvo: t", "T").replace("in Carvo", "there")
    assert any("answer keys" in p for p in teacher.check_answer(record, no_key))
    assert "markup" in teacher.check_answer(record, "**" + good)
    with_year = good.replace("Dovan [c00]", "Dovan in 1911 [c00]")
    assert teacher.check_answer(record, with_year) == []  # 1911 is in the excerpt
    wrong_year = good.replace("Dovan [c00]", "Dovan in 1912 [c00]")
    assert any("1912" in p for p in teacher.check_answer(record, wrong_year))


def test_rewrite_retries_then_gives_up():
    record = musique_record()
    good = "Carvo: Mirela Dovan designed the Halvor Bridge [c00] and was born in Carvo [c02]."
    text, attempts = teacher.rewrite(record, scripted("Carvo.", good), SETTINGS)
    assert text == good and len(attempts) == 2 and attempts[1]["temperature"] == 0.7
    text, attempts = teacher.rewrite(record, scripted("Carvo.", "Carvo [c00]."), SETTINGS)
    assert text is None and all(a["problems"] for a in attempts)


def test_patches_skip_test_split_and_carry_provenance():
    import dataclasses

    good_q = world_record()
    test_record = dataclasses.replace(world_record("known"), split="test")
    name = next(e.name for e in good_q.trace.graph.entities if e.name in good_q.question)
    paraphrase = f"Regarding {name}: {good_q.question.rstrip('?.')}?"
    results = []
    patches, summary = teacher.teacher_patches(
        [good_q, test_record], scripted(paraphrase), SETTINGS, "agent:test", results.append
    )
    assert [p["record"] for p in patches] == [good_q.id]
    assert patches[0]["set"] == {"question": paraphrase} and patches[0]["author"] == "agent:test"
    assert summary["counts"]["question:accepted"] == 1 and len(results) == 1


def test_run_writes_patches_that_curate_applies(monkeypatch, tmp_path):
    from ragdoll.dataset import build, curate
    from ragdoll.records import read_records, split_path

    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    dataset = run_config_from_dict(
        {
            "name": "d",
            "kind": "dataset",
            "dataset": {
                "allowed_licences": ["Apache-2.0", "CC-BY-SA-4.0"],
                "imports": [{"format": "musique", "path": str(SAMPLE), "splits": ["train"]}],
            },
        }
    )
    dataset_dir, ok = build.build(dataset)
    assert ok
    good = "Carvo: Mirela Dovan designed the Halvor Bridge [c00] and was born in Carvo [c02]."

    def chat(messages, temperature=0.0):
        text = good if "Halvor" in messages[-1]["content"] else "x"
        return Completion(text, None, text, "", 1, 1, "stop")

    config = run_config_from_dict(
        {"name": "t", "kind": "teacher", "teacher": {"dataset_dir": str(dataset_dir)}}
    )
    run_dir = teacher.run(config, chat=chat, author="agent:stand-in")
    report = json.loads((run_dir / "teacher.json").read_text())
    assert report["patches"] == 1 and report["prompt_version"] == teacher.TEACHER_PROMPT_VERSION
    curate_config = tmp_path / "c.toml"
    curate_config.write_text(
        f'name = "c"\nkind = "dataset"\n[curate]\nbase_dir = "{dataset_dir}"\n'
        'teacher_run = "t"\nallowed_licences = ["CC-BY-SA-4.0"]\n'
    )
    assert curate.main([str(curate_config)]) == 0
    (curated,) = (tmp_path / "runs").glob("dataset/*-c")
    record = next(r for r in read_records(split_path(curated, "train")) if "Halvor" in r.question)
    assert record.answer == good and record.provenance.lineage[-1]["author"] == "agent:stand-in"


def test_config_refuses_test_split():

    with pytest.raises(ConfigError, match="never test"):
        TeacherConfig(dataset_run="x", splits=("train", "test"))


def test_question_predicates_direction_and_possessives():
    from ragdoll.records import Record

    base = world_record()
    name = next(e.name for e in base.trace.graph.entities if e.name in base.question)
    import dataclasses

    def check(original, paraphrase):
        return teacher.check_question(dataclasses.replace(base, question=original), paraphrase)

    assert isinstance(base, Record)
    assert teacher.asked_predicates("Find the founding year of the home town of X.") == [
        "founding year",
        "home town",
    ]
    assert check(f"What is the birth year of {name}?", f"When was {name} born?") == []
    assert (
        check(
            f"Find the founding year of the employer of {name}.",
            f"When was {name}'s employer founded?",
        )
        == []
    )
    dropped = check(f"Find the sector of the employer of {name}.", f"Who employs {name}?")
    assert any("asks no longer about" in p for p in dropped)
    flipped = check(
        f"Which has the higher mass, {name} or {name}?", f"Which is lighter, {name} or {name}?"
    )
    assert any("direction" in p for p in flipped)
    two = check(
        f"Find the sector of the maker of {name}.",
        f"Who is the maker of {name} and what sector is it in?",
    )
    assert "more than one question" in two


def test_answer_meta_negation_and_position():
    record = musique_record()
    good = "Carvo: Mirela Dovan designed the Halvor Bridge [c00] and was born in Carvo [c02]."
    meta = good.replace("Carvo: ", "The rewritten answer is Carvo: ")
    assert any("talks about the task" in p for p in teacher.check_answer(record, meta))
    negated = good.replace("was born", "was not born")
    assert any("negation" in p for p in teacher.check_answer(record, negated))
    middle = (
        "Mirela Dovan designed the Halvor Bridge [c00]. She was born in Carvo [c02]. "
        "She designed it well."
    )
    assert "answer not in the first or last sentence" in teacher.check_answer(record, middle)


def test_question_who_and_literal_relations():
    import dataclasses

    base = world_record()
    name = next(e.name for e in base.trace.graph.entities if e.name in base.question)

    def check(original, paraphrase):
        return teacher.check_question(dataclasses.replace(base, question=original), paraphrase)

    assert any(
        "'who' asks" in p
        for p in check(
            f"What is the profession of the designer of {name}?",
            f"Who is the profession of the designer of {name}?",
        )
    )
    assert (
        check(
            f"What is the profession of the designer of {name}?",
            f"What does the designer of {name} do for a living, by profession?",
        )
        == []
    )
    moved = check(
        f"Find the length of the river of the mouth settlement of {name}.",
        f"How long is the river at the mouth of the {name} settlement?",
    )
    assert any("asks no longer about" in p for p in moved)


def test_reuse_run_rechecks_recorded_replies(monkeypatch, tmp_path):
    from ragdoll.dataset import build

    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "runs"))
    dataset = run_config_from_dict(
        {
            "name": "d",
            "kind": "dataset",
            "dataset": {
                "allowed_licences": ["Apache-2.0", "CC-BY-SA-4.0"],
                "imports": [{"format": "musique", "path": str(SAMPLE), "splits": ["train"]}],
            },
        }
    )
    dataset_dir, ok = build.build(dataset)
    assert ok
    first = "Mirela Dovan designed it [c00]. The draft says she was born in Carvo [c02]."

    def chat(messages, temperature=0.0):
        text = first if "Halvor" in messages[-1]["content"] else "x"
        return Completion(text, None, text, "", 1, 1, "stop")

    config = {"kind": "teacher", "teacher": {"dataset_dir": str(dataset_dir), "attempts": 1}}
    teacher.run(run_config_from_dict({"name": "t", **config}), chat=chat, author="agent:a")
    again = run_config_from_dict(
        {"name": "t2", **config, "teacher": {**config["teacher"], "reuse_run": "t"}}
    )

    def refuse(*args, **kwargs):
        raise AssertionError("no model may be asked")

    monkeypatch.setattr(teacher, "GGUFModel", refuse)
    run_dir = teacher.run(again)
    report = json.loads((run_dir / "teacher.json").read_text())
    assert report["author"] == "agent:a" and report["reused_replies_from"].endswith("-t")
    assert report["patches"] == 0 and report["checks_version"] == teacher.TEACHER_CHECKS_VERSION

    # A rebuilt copy of the dataset (another directory) reuses the replies of
    # unchanged texts without a model; a changed text goes to the model.
    copy = tmp_path / "copy"
    shutil.copytree(dataset_dir, copy)
    rebuilt = run_config_from_dict(
        {
            "name": "t3",
            "kind": "teacher",
            "teacher": {"dataset_dir": str(copy), "attempts": 1, "reuse_run": "t"},
        }
    )
    report = json.loads((teacher.run(rebuilt) / "teacher.json").read_text())
    assert report["asked_model"] == [] and report["author"] == "agent:a"
    train = copy / "train.jsonl"
    train.write_text(train.read_text().replace("Mirela Dovan", "Mirela Dovar"))
    asked = []

    def live(messages, temperature=0.0):
        asked.append(messages[-1]["content"])
        return Completion("x", None, "x", "", 1, 1, "stop")

    rebuilt = run_config_from_dict(
        {
            "name": "t4",
            "kind": "teacher",
            "teacher": {"dataset_dir": str(copy), "attempts": 1, "reuse_run": "t"},
        }
    )
    report = json.loads(
        (teacher.run(rebuilt, chat=live, author="agent:b") / "teacher.json").read_text()
    )
    assert len(report["asked_model"]) == 1 and len(asked) == 1 and "Dovar" in asked[0]
    assert report["author"] == "agent:b"


def test_answer_prompt_lists_cited_chunks_and_facts():
    record = musique_record()
    chunks = {c.id: c.text for c in record.trace.graph.chunks}
    # MuSiQue prompts are what they were with prompt version 1: the cited chunks' text.
    expected = "\n".join(f"[{c}] {chunks[c]}" for c in record.citations)
    assert (
        f"Excerpts:\n{expected}\n\nDraft answer:" in teacher.answer_messages(record)[1]["content"]
    )

    kqapro = paths.REPO_ROOT / "tests" / "data" / "kqapro-sample" / "train.json"
    records = import_records(ImportConfig(format="kqapro", path=kqapro))[0]
    record = next(r for r in records if r.question.startswith("Which city is the capital"))
    assert teacher.kind_of(record) == "answer"
    prompt = teacher.answer_messages(record)[1]["content"]
    assert "Excerpts:\n[f-q2-capital-q4] Republic of Ostara | capital | Saltholm\n" in prompt
    good = "Saltholm is the capital of the Republic of Ostara [f-q2-capital-q4]."
    assert teacher.check_answer(record, good) == []


def test_question_checks_keep_names_and_inverse_direction():
    records = generate_worlds_records(WorldsConfig(count=40), seed=3)
    river = next(r for r in records if " river of " in r.question and r.task_type == "query_trace")
    name = re.search(r"river of ([A-Z][\w-]*(?: [A-Z][\w-]*)*)", river.question).group(1)
    glued = river.question.replace(f"the river of {name}", f"the {name} River")
    assert f"name turned into another: '{name} River'" in teacher.check_question(river, glued)

    inverse = next(r for r in records if r.trace is not None and r.trace.pattern == "inverse")
    match = teacher._INVERSE_RE.search(inverse.question)
    name = match.group("name1") or match.group("name2")
    relation = match.group("rel1") or match.group("rel2")
    flipped = f"Who is the {relation} of {name}?"
    assert f"asks for the {relation} of {name} instead" in teacher.check_question(inverse, flipped)
    assert not any("instead" in p for p in teacher.check_question(inverse, inverse.question))


def test_answer_key_in_a_citation_id_does_not_count():
    kqapro = paths.REPO_ROOT / "tests" / "data" / "kqapro-sample" / "train.json"
    records = import_records(ImportConfig(format="kqapro", path=kqapro))[0]
    record = next(r for r in records if r.question.startswith("Which city is the capital"))
    record = dataclasses.replace(record, answer_keys=("capital",))
    problems = teacher.check_answer(record, "Ostara goes with Saltholm [f-q2-capital-q4].")
    assert "answer keys missing: ['capital']" in problems
    assert "answer not in the first or last sentence" in problems


def test_yes_no_answers_keep_their_verdict_first():
    kqapro = paths.REPO_ROOT / "tests" / "data" / "kqapro-sample" / "train.json"
    records = import_records(ImportConfig(format="kqapro", path=kqapro))[0]
    record = next(r for r in records if r.question.startswith("Was the Harbour Party founded"))
    assert record.answer_keys == ("yes",)
    good = "Yes, the Harbour Party was founded in 1947 [f-q6-inception], before 1950."
    assert teacher.check_answer(record, good) == []
    late = "The Harbour Party was founded in 1947 [f-q6-inception], so yes, before 1950."
    assert "does not start with 'yes'" in teacher.check_answer(record, late)
