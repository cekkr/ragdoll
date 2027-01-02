from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ragdoll.config import DatasetConfig, ImportConfig, PlanningConfig, RetrievalConfig
from ragdoll.context import NOT_IN_CONTEXT
from ragdoll.dataset.build import collect
from ragdoll.dataset.importers import IMPORTERS, ImportFailed, import_records, wikipedia_url
from ragdoll.dataset.validate import validate_records
from ragdoll.finetune.traces import repair_rounds, replay_record

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "musique-sample.jsonl"


def musique(**kwargs):
    return import_records(ImportConfig(format="musique", path=SAMPLE, **kwargs))


def test_registry_matches_config_formats():
    from ragdoll.config import IMPORT_FORMATS

    assert set(IMPORTERS) == set(IMPORT_FORMATS)


def test_musique_conversion():
    records, stats = musique()
    assert stats["outcomes"] == {"converted": 2, "converted_unanswerable": 1}
    assert stats["licence"] == "CC-BY-SA-4.0" and stats["licence_verified"]
    first = records[0]
    assert first.task_type == "query_trace" and first.trace.pattern == "decomposed"
    assert first.context.items == ()
    texts = [q["text"] for r in first.trace.rounds for q in r.queries]
    assert texts == ["Who designed the Halvor Bridge?", "Where was Mirela Dovan born?"]
    assert [r.expect for r in first.trace.rounds] == [("c00",), ("c02",), ()]
    assert first.citations == ("c00", "c02") and first.answer_keys == ("Carvo",)
    hops = records[1].trace.rounds[0].queries[0]["text"]
    assert hops == "Orrin Lake drains into"
    assert not records[2].answerable and records[2].answer == NOT_IN_CONTEXT
    report = validate_records(records, allowed_licences=["CC-BY-SA-4.0"])
    assert report.ok, report.to_dict()["issues"]
    # Wikipedia text: each source links to its article, for attribution.
    source = first.trace.graph.sources[0]
    assert source.licence == "CC-BY-SA-4.0"
    assert source.uri == wikipedia_url(source.title)


def test_wikipedia_url():
    assert wikipedia_url("Halvor Bridge") == "https://en.wikipedia.org/wiki/Halvor_Bridge"
    assert wikipedia_url("AC/DC") == "https://en.wikipedia.org/wiki/AC/DC"
    assert wikipedia_url("Rock & Roll (song)?") == (
        "https://en.wikipedia.org/wiki/Rock_%26_Roll_(song)%3F"
    )
    assert wikipedia_url("Café") == "https://en.wikipedia.org/wiki/Caf%C3%A9"


def test_counterfactual_names_do_not_depend_on_the_hash_seed():
    code = (
        "from ragdoll.dataset.importers import _counterfactual_names as f;"
        "print(f('x', ['Keith Richards', 'Rolling Stones', 'Mick Jagger', 'Brian Jones']))"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in range(6)
    }
    assert len(outputs) == 1


def test_counterfactual_replaces_names_everywhere():
    records, _ = musique(counterfactual=True)
    first = records[0]
    subs = first.provenance.params["substitutions"]
    assert set(subs) >= {"Mirela Dovan", "Dovan", "Carvo"}
    assert subs["Dovan"] == subs["Mirela Dovan"].split()[-1]
    graph_text = " ".join(c.text for c in first.trace.graph.chunks)
    assert "Mirela Dovan" not in graph_text and subs["Mirela Dovan"] in graph_text
    assert first.answer_keys == (subs["Carvo"],)
    assert first.provenance.lineage[0]["op"] == "counterfactual"
    assert first.id.endswith(".cf") and first.group == musique()[0][0].group


def test_licence_must_match_or_be_given(tmp_path):
    with pytest.raises(ImportFailed, match="differs from the verified"):
        musique(licence="MIT")
    with pytest.raises(ImportFailed, match="not found"):
        import_records(ImportConfig(format="musique", path=tmp_path / "missing.jsonl"))


def test_malformed_input_names_the_line(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "x"}) + "\n")
    with pytest.raises(ImportFailed, match="bad.jsonl:1"):
        import_records(ImportConfig(format="musique", path=bad))


def test_replay_finds_redundant_rounds_and_repair_fixes_them():
    records, _ = musique()
    settings = RetrievalConfig(), PlanningConfig()
    assert replay_record(records[0], *settings).ok
    assert repair_rounds(records[0], *settings) is None  # nothing to repair
    for record in records[1:]:
        replay = replay_record(record, *settings)
        assert not replay.ok and "the planner ran" in replay.problems[0]
        fixed = repair_rounds(record, *settings)
        assert fixed is not None and len(fixed) < len(record.trace.rounds)
        trace = record.trace.__class__(record.trace.pattern, record.trace.graph, fixed)
        repaired = record.__class__(**{**record.__dict__, "trace": trace})
        assert replay_record(repaired, *settings).ok


def test_musique_groups_join_shared_hops_and_questions(tmp_path):
    lines = [json.loads(line) for line in SAMPLE.read_text().splitlines() if line.strip()]
    first, second, third = lines
    # A composition that reuses hop 902 of the first example.
    shared_hop = {
        **first,
        "id": "2hop__905_902",
        "question": "Where was the architect of the Halvor Bridge born?",
    }
    shared_hop["question_decomposition"] = [
        {**first["question_decomposition"][0], "id": 905},
        first["question_decomposition"][1],
    ]
    # Another composition with the same question text and no shared hop.
    same_question = {**second, "id": "3hop1__1_2_3", "question": second["question"].upper()}
    same_question["question_decomposition"] = [
        {**step, "id": 1000 + n} for n, step in enumerate(second["question_decomposition"])
    ]
    path = tmp_path / "musique.jsonl"
    rows = [shared_hop, first, second, third, same_question]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    records, _ = import_records(ImportConfig(format="musique", path=path))
    groups = {r.id: r.group for r in records}
    assert groups["mq.2hop__905_902"] == groups["mq.2hop__901_902"] == "musique-2hop__901_902"
    assert groups["mq.3hop1__1_2_3"] == groups["mq.3hop1__911_912_913"] == "musique-3hop1__1_2_3"
    assert groups["mq.2hop__921_922"] == "musique-2hop__921_922"
    # Groups come from the whole file, so a limit keeps them; a limit samples by id hash.
    limited, _ = import_records(ImportConfig(format="musique", path=path, limit=2))
    assert len(limited) == 2 and all(r.group == groups[r.id] for r in limited)
    larger, _ = import_records(ImportConfig(format="musique", path=path, limit=3))
    assert {r.id for r in limited} < {r.id for r in larger}


def test_counterfactual_variant_is_not_a_duplicate():
    plain, _ = musique()
    variants, _ = musique(counterfactual=True)
    assert plain[0].question == variants[0].question
    report = validate_records(plain + variants, allowed_licences=["CC-BY-SA-4.0"])
    codes = {issue["code"] for issue in report.to_dict()["issues"]}
    assert not codes & {"exact_duplicate", "exact_duplicate_split"}, codes


def test_detokenize_ptb_text():
    from ragdoll.dataset.importers import detokenize

    assert detokenize("the ``general clause ''and the`` proper clause'' gave") == (
        'the "general clause" and the "proper clause" gave'
    )
    assert detokenize("finale, ``The Job, ''she left") == 'finale, "The Job," she left'
    assert detokenize("it wo n't , is n't Pam 's ( 1990 ) ?") == "it won't, isn't Pam's (1990)?"
    assert detokenize("next - to - last") == "next - to - last"
    assert detokenize("plain text.") == "plain text."


def test_counterfactual_without_effect_is_skipped():
    from ragdoll.dataset.importers import _musique_record

    data = {
        "id": "2hop__1_2",
        "question": "What genre is the band known for?",
        "answer": "Gangsta rap",
        "answer_aliases": [],
        "answerable": True,
        "paragraphs": [
            {
                "idx": 0,
                "title": "Band",
                "paragraph_text": "The band plays rap.",
                "is_supporting": True,
            },
            {
                "idx": 1,
                "title": "Rap",
                "paragraph_text": "Its style is gangsta rap.",
                "is_supporting": True,
            },
        ],
        "question_decomposition": [
            {"id": 1, "question": "band genre", "answer": "rap", "paragraph_support_idx": 0},
            {
                "id": 2,
                "question": "style of #1",
                "answer": "gangsta rap",
                "paragraph_support_idx": 1,
            },
        ],
    }
    record, status = _musique_record(data, "CC-BY-SA-4.0", True, "g")
    assert record is None and status == "skipped_no_names"
    record, status = _musique_record(data, "CC-BY-SA-4.0", False, "g")
    assert record is not None


def test_counterfactual_with_two_names_for_the_answer_is_skipped():
    from ragdoll.dataset.importers import _musique_record

    def convert(last, counterfactual=True):
        data = {
            "id": "2hop__3_4",
            "question": "Which country is the home of the Velka Mill in?",
            "answer": "Dunmere Union",
            "answer_aliases": ["DUN"],
            "paragraphs": [
                {"idx": 0, "title": "Mill", "paragraph_text": "The Velka Mill is in Carvo."},
                {"idx": 1, "title": "Carvo", "paragraph_text": last},
            ],
            "question_decomposition": [
                {"id": 3, "question": "mill town", "answer": "Carvo", "paragraph_support_idx": 0},
                {
                    "id": 4,
                    "question": "country of #1",
                    "answer": "Dunmere Union",
                    "paragraph_support_idx": 1,
                },
            ],
        }
        return _musique_record(data, "CC-BY-SA-4.0", counterfactual, "g")

    both = "Carvo is a town on DUN Route 7, Dunmere Union."
    assert convert(both) == (None, "skipped_split_names")
    assert convert(both, counterfactual=False)[1] == "converted"
    assert convert("Carvo is a town in the Dunmere Union.")[1] == "converted"


def test_surnames_are_renamed_only_for_people():
    from ragdoll.dataset.importers import _counterfactual_names, _person_answers

    questions = [
        "Who designed the Halvor Bridge?",
        "#1 >> spouse",
        "#2 >> applies to jurisdiction",
        "Who invaded South Korea?",
        "Who is the manufacturer of the Velka Mk II?",
    ]
    answers = ["Mirela Dovan", "Osric Lend", "European Union", "North Varn", "Brannock Works"]
    persons = _person_answers(questions, answers)
    assert persons == {"Mirela Dovan", "Osric Lend"}
    names = _counterfactual_names("x", answers, persons=persons)
    assert set(answers) <= set(names)
    assert {"Dovan", "Lend"} <= set(names)
    assert not {"Union", "Varn", "Works"} & set(names)


def test_short_forms_are_renamed_unless_another_name_uses_them():
    from ragdoll.dataset.importers import _counterfactual_names

    watt = ["Lap Engine was built by James Watt.", "In 1754 Watt studied in Glasgow."]
    assert "Watt" in _counterfactual_names("x", ["James Watt"], paragraphs=watt)
    union = ["The European Union has 27 members.", "The Union was founded in 1993."]
    assert "Union" in _counterfactual_names("x", ["European Union"], paragraphs=union)
    other = [*union, "The Soviet Union dissolved in 1991."]
    assert "Union" not in _counterfactual_names("x", ["European Union"], paragraphs=other)
    never_alone = ["Orange County lies south of Los Angeles."]
    assert "County" not in _counterfactual_names("x", ["Orange County"], paragraphs=never_alone)


def test_aliases_are_kept_only_when_they_can_only_mean_the_answer():
    from ragdoll.dataset.importers import _aliases

    question, step = "Who led the Halvor Union?", "Orrin Lake"
    listed = ["Vale", "uni", "V", "MARA VALE", "Orrin Lake", "Halvor Union", "M. Vale"]
    assert _aliases("Mara Vale", listed, [question, step]) == ["M. Vale", "Vale"]


def test_a_step_that_refers_to_no_earlier_answer_is_skipped(tmp_path):
    first = json.loads(SAMPLE.read_text(encoding="utf-8").splitlines()[0])
    first["question_decomposition"][0]["question"] = "Who built #4?"
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(first) + "\n")
    records, stats = import_records(ImportConfig(format="musique", path=path))
    assert records == [] and stats["outcomes"] == {"skipped_bad_reference": 1}


def test_a_reviewed_list_imports_exactly_its_records(tmp_path):
    everything, _ = musique()
    first = everything[0]
    path = tmp_path / "list.json"

    def write(*entries):
        path.write_text(json.dumps({"questions": [{"id": i, "question": q} for i, q in entries]}))

    write((first.id, first.question), ("mq.other", "Another file?"))
    records, stats = musique(records=path)
    assert records == [first]  # the same record, its group included
    assert stats["records_list"] == str(path)
    assert musique(records=path, counterfactual=True)[0] == []  # the list has the plain id

    settings = {"allowed_licences": ("CC-BY-SA-4.0",)}
    spec = ImportConfig(format="musique", path=SAMPLE, records=path, splits=("validation",))
    with pytest.raises(ImportFailed, match="mq.other"):
        collect(DatasetConfig(imports=(spec,), **settings), seed=1)
    write((first.id, first.question))
    (built,), _, _ = collect(DatasetConfig(imports=(spec,), **settings), seed=1)
    assert built.id == first.id and built.split == "validation"

    write((first.id, "Another question?"))
    with pytest.raises(ImportFailed, match="has changed"):
        musique(records=path)
    write((first.id, first.question), (first.id, first.question))
    with pytest.raises(ImportFailed, match="repeats an id"):
        musique(records=path)


def test_the_long_question_list_is_held_out_and_reviewed():
    root = Path(__file__).resolve().parents[2] / "examples" / "validation"
    data = json.loads((root / "musique-long.json").read_text(encoding="utf-8"))
    entries = data["questions"]
    examples = {e["id"].removesuffix(".cf") for e in entries}
    assert len(examples) == len(entries) == 206  # never a question and its renamed twin
    assert {e["passages"] for e in entries} == {3, 4}
    panel = json.loads((root / "readiness-100.json").read_text(encoding="utf-8"))["questions"]
    assert not examples & {e["id"].removesuffix(".cf") for e in panel}
