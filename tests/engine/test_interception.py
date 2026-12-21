"""Catching known mistakes in answers: engine interception, catalogue CLI, engine graph."""

from __future__ import annotations

import json

import pytest

from ragdoll.backends.gguf import Completion
from ragdoll.config import ConfigError, EngineConfig, PitfallConfig, run_config_from_dict
from ragdoll.engine import pitfalls as pitfalls_cli
from ragdoll.engine.answer import Engine, format_answer
from ragdoll.engine.ingest import IngestError, build_engine_kg
from ragdoll.engine.retrieval import Retriever
from ragdoll.engine.service import open_service
from ragdoll.engine.store import MemoryGraphStore
from ragdoll.knowledge import load_kg, save_kg
from ragdoll.paths import REPO_ROOT
from ragdoll.pitfalls import REVISION_SYSTEM_PROMPT, catalogue_problems, pitfalls

CATALOGUE = REPO_ROOT / "examples" / "pitfalls" / "python-pitfalls.json"
TOY_KG = REPO_ROOT / "examples" / "toy-kg.json"
WRONG = "```python\ndef add(item, items=[]):\n    items.append(item)\n    return items\n```"
RIGHT = (
    "```python\ndef add(item, items=None):\n    if items is None:\n        items = []\n"
    "    items.append(item)\n    return items\n```\nIt follows [pit-mutable-default.fix]."
)


@pytest.fixture(scope="module")
def kg():
    return build_engine_kg(EngineConfig(kg_path=TOY_KG, pitfalls=(CATALOGUE,)))


def _scripted(*texts):
    seen = []

    def chat(messages):
        seen.append(messages)
        text = texts[min(len(seen), len(texts)) - 1]
        return Completion(text, None, text, "prompt", 10, 5, "stop")

    return chat, seen


def test_engine_graph_merges_checked_catalogues(kg, tmp_path):
    assert "pit-mutable-default" in kg and "f-zorvex7-open" in kg
    assert "+python-pitfalls." in kg.version
    only = build_engine_kg(EngineConfig(pitfalls=(CATALOGUE,)))
    assert only.id == "python-pitfalls"
    broken = load_kg(CATALOGUE)
    fact = next(f for f in broken.facts if f.id == "pit-mutable-default.detection-pattern")
    bad = tmp_path / "bad.json"
    data = broken.to_dict()
    for item in data["facts"]:
        if item["id"] == fact.id:
            item["value"] = "never-matches"
    bad.write_text(json.dumps(data))
    with pytest.raises(IngestError, match="misses the wrong example"):
        build_engine_kg(EngineConfig(pitfalls=(bad,)))


def test_answer_with_a_known_mistake_is_revised(kg):
    chat, seen = _scripted(WRONG, RIGHT)
    engine = Engine(
        Retriever(MemoryGraphStore(kg)),
        chat,
        pitfalls=PitfallConfig(check=True),
        catalogue=pitfalls(kg),
    )
    result = engine.answer("Write a function that appends an item to a list.")
    assert result.text == RIGHT
    assert len(seen) == 2 and seen[1][0]["content"] == REVISION_SYSTEM_PROMPT
    revision_prompt = seen[1][1]["content"]
    assert "[pit-mutable-default.fix] Mutable default argument | fix |" in revision_prompt
    assert "Draft answer:\n" + WRONG in revision_prompt
    report = result.pitfalls
    assert report["revisions"] == 1 and report["drafts"] == [WRONG]
    assert report["found"][0][0]["pitfall"] == "pit-mutable-default"
    assert report["remaining"] == []
    # The revised answer cites a fix that is now in its context.
    assert result.citations == ("pit-mutable-default.fix",) and not result.invalid_citations
    assert "pit-mutable-default.fix" in result.retrieval.items
    assert result.to_dict()["pitfalls"]["revisions"] == 1
    assert "revised for known mistakes: Mutable default argument" in format_answer(result)


def test_revisions_are_bounded_and_what_remains_is_reported(kg):
    chat, seen = _scripted(WRONG)
    engine = Engine(
        Retriever(MemoryGraphStore(kg)),
        chat,
        pitfalls=PitfallConfig(check=True, max_revisions=2),
        catalogue=pitfalls(kg),
    )
    result = engine.answer("Write a function that appends an item to a list.")
    assert len(seen) == 3 and result.pitfalls["revisions"] == 2
    assert [h["pitfall"] for h in result.pitfalls["remaining"]] == ["pit-mutable-default"]
    assert "known mistakes still in the code" in format_answer(result)


def test_check_off_or_clean_code_changes_nothing(kg):
    chat, seen = _scripted(WRONG)
    plain = Engine(Retriever(MemoryGraphStore(kg)), chat).answer("Append an item.")
    assert plain.text == WRONG and plain.pitfalls is None and len(seen) == 1
    chat, seen = _scripted(RIGHT)
    checked = Engine(
        Retriever(MemoryGraphStore(kg)),
        chat,
        pitfalls=PitfallConfig(check=True),
        catalogue=pitfalls(kg),
    ).answer("Append an item.")
    assert checked.text == RIGHT and len(seen) == 1
    assert checked.pitfalls == {
        "version": "1",
        "revision_format": "1",
        "found": [],
        "drafts": [],
        "revisions": 0,
        "remaining": [],
    }


def _config(tmp_path, **pitfalls_section):
    return run_config_from_dict(
        {
            "name": "pitfall-service",
            "kind": "engine",
            "engine": {"kg_path": str(TOY_KG), "pitfalls": [str(CATALOGUE)]},
            "pitfalls": pitfalls_section,
        }
    )


def test_service_logs_pitfall_reports(tmp_path):
    chat, _ = _scripted(WRONG, RIGHT)
    with open_service(_config(tmp_path, check=True), run_dir=tmp_path, chat=chat) as service:
        assert service.health()["pitfalls"] == 23
        served = service.answer("Write a function that appends an item to a list.")
        payload = served.payload()
        assert payload["pitfalls"]["revisions"] == 1 and "drafts" not in payload["pitfalls"]
        assert served.payload(trace=True)["pitfalls"]["drafts"] == [WRONG]
    logged = json.loads((tmp_path / "requests.jsonl").read_text().splitlines()[-1])
    assert logged["pitfalls"]["drafts"] == [WRONG]

    from ragdoll.dataset.requests import worklist

    entries, summary = worklist([tmp_path / "requests.jsonl"])
    assert summary["by_reason"]["pitfall"] == 1
    assert entries[0]["pitfalls"] == ["pit-mutable-default"]
    assert entries[0]["pitfall_revisions"] == 1


def test_service_refuses_a_broken_catalogue_when_checking(tmp_path):
    data = load_kg(CATALOGUE).to_dict()
    data["facts"] = [f for f in data["facts"] if f["id"] != "pit-mutable-default.fix"]
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(data))
    config = run_config_from_dict(
        {"name": "x", "kind": "engine", "engine": {"pitfalls": [str(broken)]}}
    )
    errors = (ConfigError, IngestError)
    with pytest.raises(errors, match="missing fix"), open_service(config, chat=_scripted("x")[0]):
        pass


def test_cli_lists_validates_and_checks(capsys, tmp_path):
    assert pitfalls_cli.main(["list", str(CATALOGUE)]) == 0
    assert "23 pitfalls in python-pitfalls" in capsys.readouterr().out
    assert pitfalls_cli.main(["validate", str(CATALOGUE)]) == 0
    code = tmp_path / "snippet.py"
    code.write_text("def f(x, seen=set()):\n    return x in seen\n")
    assert pitfalls_cli.main(["check", str(CATALOGUE), str(code)]) == 1
    hit = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert hit["pitfall"] == "pit-mutable-default" and hit["line"] == 1
    answer = tmp_path / "answer.md"
    answer.write_text("Use `x == None`? No:\n```python\nif x is None:\n    pass\n```\n")
    assert pitfalls_cli.main(["check", "--answer", str(CATALOGUE), str(answer)]) == 0


def test_cli_add_learns_a_new_mistake(capsys, tmp_path):
    catalogue = tmp_path / "pitfalls.json"
    save_kg(load_kg(CATALOGUE), catalogue)
    args = [
        "add",
        str(catalogue),
        "--name",
        "Mean of a possibly empty list",
        "--applies-to",
        "averages of lists that may be empty",
        "--mistake",
        "`sum(xs) / len(xs)` raises ZeroDivisionError when the list is empty",
        "--fix",
        "check for an empty list first and return a default or raise a clear error",
        "--pattern",
        r"/\s*len\((\w+)\)(?![^\n]*\bif\s+\1\b)",
        "--wrong",
        "mean = sum(xs) / len(xs)",
        "--right",
        "mean = sum(xs) / len(xs) if xs else 0.0",
    ]
    assert pitfalls_cli.main(args) == 0
    assert "added pit-mean-of-a-possibly-empty-list" in capsys.readouterr().out
    grown = load_kg(catalogue)
    assert grown.version == "2" and catalogue_problems(grown) == []
    # The engine catches it from the next start on.
    engine_kg = build_engine_kg(EngineConfig(pitfalls=(catalogue,)))
    assert any(p.id == "pit-mean-of-a-possibly-empty-list" for p in pitfalls(engine_kg))
    # A pattern that fires on a right example already in the catalogue is refused.
    args[args.index("--pattern") + 1] = r"="
    args[args.index("--name") + 1] = "Too broad"
    assert pitfalls_cli.main(args) == 2
    assert "refused" in capsys.readouterr().err
    assert load_kg(catalogue).version == "2"
