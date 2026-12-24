from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ragdoll.config import ConfigError, run_config_from_dict
from ragdoll.dataset import probes as wordings
from ragdoll.dataset_files import load_manifest
from ragdoll.probes import Part, Probe, read_probes

NAMES = {
    "e-ada": "Ada Quill",
    "type:e-ada": "person",
    "e-mill": "Pellworth Mill",
    "type:e-mill": "organization",
    "e-low": "Lowfen",
    "type:e-low": "settlement",
}
CHAIN = Probe(
    "pb-1",
    "chain",
    (
        Part("lookup", "What is the employer of Ada Quill?", "e-ada", "employer"),
        Part(
            "lookup", "What is the headquarters of that organization?", None, "headquarters", (0,)
        ),
    ),
    ("f-1", "f-2"),
    ("Pellworth Mill", "Lowfen"),
)
HOLDERS = Probe(
    "pb-2",
    "holders",
    (
        Part("holders", "List every device whose designer is Ada Quill.", "e-ada", "designer"),
        Part("count", "How many entries does the list of part 1 have?", of=(0,)),
    ),
    ("f-3",),
    (("Momar-94",), 1),
)
BRIDGE_STEP = Probe(
    "pb-3",
    "bridge",
    (
        CHAIN.parts[0],
        Part("lookup", "What is the region of the answer of part 1?", None, "region", (0,)),
    ),
    ("f-1", "f-4"),
    ("Pellworth Mill", "Armo Reach"),
)


@pytest.mark.parametrize(
    ("probe", "number", "text", "problem"),
    [
        (CHAIN, 0, "Which organization does Ada Quill work for?", None),
        (CHAIN, 0, "What is the employer of Ada Quill?", "unchanged"),
        (CHAIN, 0, "Which organization does Ada work for?", "not named verbatim"),
        (CHAIN, 0, "Does Ada Quill work for Pellworth Mill?", "names the answer"),
        (CHAIN, 0, "Where was Ada Quill born?", "does not ask for the employer"),
        (CHAIN, 0, "Who does Ada Quill from Hexham work for?", "names or numbers"),
        (CHAIN, 0, "Who does Ada Quill not work for?", "adds a negation"),
        (CHAIN, 0, "List every organization Ada Quill works for.", "asks for a list"),
        (CHAIN, 0, "Ada Quill works where? And why?", "not one short question"),
        (CHAIN, 1, "Where is that organization based?", None),
        (CHAIN, 1, "Where is the organization based?", "earlier part"),
        (HOLDERS, 0, "Which devices, all of them, did Ada Quill design?", None),
        (HOLDERS, 0, "Which device did Ada Quill design?", "every entry"),
        (HOLDERS, 0, "Who designed all of the things by Ada Quill?", "what to list"),
        (BRIDGE_STEP, 1, "Which region does the answer of part 1 lie in?", None),
        (BRIDGE_STEP, 1, "Which region does that place lie in?", "earlier part"),
    ],
)
def test_check_wording(probe, number, text, problem):
    found = wordings.check_wording(probe, number, text, NAMES)
    if problem is None:
        assert found == []
    else:
        assert any(problem in f for f in found), found


def test_failed_parts_are_retried_and_good_ones_kept():
    replies = [
        ["Which organization does Ada Quill work for?", "What is that?"],
        ["Who pays Pellworth Mill?", "Where is that organization based?"],
    ]
    temperatures = []

    def chat(messages, temperature):
        assert messages[0]["content"] == wordings.WORDING_SYSTEM
        assert "Pellworth Mill" not in messages[-1]["content"]  # never shown an answer
        temperatures.append(temperature)
        return SimpleNamespace(text=json.dumps({"parts": replies[len(temperatures) - 1]}))

    result, tried = wordings.word(CHAIN, NAMES, chat, attempts=2, retry_temperature=0.7)
    assert result.question("indirect") == (
        "1. Which organization does Ada Quill work for?\n2. Where is that organization based?"
    )
    assert (result.id, result.answers, temperatures) == (CHAIN.id, CHAIN.answers, [0.0, 0.7])
    assert set(tried[0]["problems"]) == {"2"}

    def silent(messages, temperature):
        return SimpleNamespace(text="no")

    assert wordings.word(CHAIN, NAMES, silent, attempts=1, retry_temperature=0.7)[0] is None


def test_run_writes_worded_probes_without_the_test_split(export_sft):
    sft_dir, _ = export_sft("one", 1)
    dataset_dir = json.loads((sft_dir / "sft.json").read_text())["dataset_dir"]

    def chat(messages, temperature=0.0):
        # Reword by a rule the checks accept for some relations and refuse for others.
        parts = json.loads(messages[-1]["content"])
        parts = [p.replace("What is the", "Tell me the") for p in parts]
        return SimpleNamespace(text=json.dumps({"parts": parts}))

    config = run_config_from_dict(
        {
            "name": "w",
            "kind": "teacher",
            "wordings": {"dataset_dir": dataset_dir, "count": 12, "attempts": 1},
        }
    )
    run_dir = wordings.run(config, chat=chat, author="human:test")
    report = json.loads((run_dir / wordings.REPORT_FILE).read_text())
    worded = read_probes(run_dir / wordings.PROBES_FILE)
    assert report["asked"] == 12 and 0 < report["accepted"] == len(worded) <= 12
    assert report["dataset_version"] == load_manifest(wordings.Path(dataset_dir))["dataset_version"]
    assert set(report["accepted_by_split"]) <= {"train", "validation"}
    assert all(p.has_indirect for p in worded)
    results = [json.loads(line) for line in (run_dir / wordings.RESULTS_FILE).open()]
    assert len(results) == 12
    with pytest.raises(ConfigError, match="never test"):
        run_config_from_dict(
            {"name": "w", "kind": "teacher", "wordings": {"dataset_run": "x", "splits": ["test"]}}
        )
