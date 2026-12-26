from __future__ import annotations

import pytest

from ragdoll.config import ConfigError, ImportConfig, PlanningConfig, RetrievalConfig
from ragdoll.dataset import wordnet
from ragdoll.dataset.importers import ImportFailed, import_records
from ragdoll.dataset.validate import validate_records
from ragdoll.finetune.traces import replay_record
from ragdoll.lexicon import Lexicon


def test_wordnet_import_replays_and_prunes(tmp_path, monkeypatch):
    data = Lexicon()
    for sense, word, translation in [
        ("00000001-n", "riverbank", "riva"),
        ("00000002-n", "riverbank", "sponda"),
        ("00000003-n", "floodplain", "piana"),
    ]:
        data.add(sense, "eng", word)
        data.add(sense, "ita", translation)
    data.add("00000004-n", "eng", "plane")
    data.add("00000004-n", "spa", "aeroplano")
    data.add("00000004-n", "spa", "avión")
    data.add("00000005-n", "eng", "area")
    data.add("00000005-n", "ita", "territorio")
    monkeypatch.setattr(wordnet, "load_lexicon", lambda directory: data)
    path = tmp_path / "wordnet.zip"
    path.touch()
    records, stats = import_records(ImportConfig("wordnet", path))
    assert stats["licence_verified"]
    assert len(records) == 3
    assert {r.provenance.params["source_language"] for r in records} == {"eng", "ita", "spa"}
    assert validate_records(
        records, allowed_licences=["WordNet-3.0", "CC-BY-3.0"], near_duplicate_threshold=0.9
    ).ok
    for r in records:
        assert r.trace.rounds[0].queries[0]["op"] == "search"
        assert r.trace.rounds[1].queries[0]["op"] == "about"
        assert r.trace.rounds[-1].reply["discard"]
        replay = replay_record(r, RetrievalConfig(), PlanningConfig())
        assert replay.ok and replay.final_items == r.citations == r.gold_context().items
    subset, _ = import_records(ImportConfig("wordnet", path, limit=1))
    assert len(subset) == 1 and subset[0] in records
    with pytest.raises(ImportFailed, match="licence"):
        import_records(ImportConfig("wordnet", path, licence="MIT"))
    with pytest.raises(ConfigError):
        ImportConfig("wordnet", path, counterfactual=True)
