from __future__ import annotations

import json

import pytest

from ragdoll import paths
from ragdoll.config import EngineConfig, run_config_from_dict
from ragdoll.engine import ingest
from ragdoll.knowledge import load_kg

TOY_KG = paths.REPO_ROOT / "examples" / "toy-kg.json"
TOY_DOCS = paths.REPO_ROOT / "examples" / "toy-docs"


def test_paragraphs_and_title():
    text = "# Title  here\n\nFirst   line\nsecond line.\n\n## Part\nBody.\n"
    assert ingest.paragraphs(text) == ["Title here", "First line second line.", "Part", "Body."]
    assert ingest.document_title(ingest.Path("x.md"), text) == "Title  here"
    assert ingest.document_title(ingest.Path("notes.txt"), "plain text") == "notes.txt"


def test_chunk_text_packs_paragraphs_and_splits_sentences():
    text = "# Doc\n\nOne two three.\n\nFour five six.\n\n## Next\n\nSeven eight nine ten."
    assert ingest.chunk_text(text, 6, title="Doc") == [
        "One two three. Four five six.",
        "Next Seven eight nine ten.",
    ]
    assert ingest.chunk_text(text, 100) == [
        "Doc One two three. Four five six. Next Seven eight nine ten."
    ]
    long = "Alpha beta gamma. Delta epsilon zeta eta theta iota kappa."
    assert ingest.chunk_text(long, 4) == [
        "Alpha beta gamma.",
        "Delta epsilon zeta eta",
        "theta iota kappa.",
    ]
    assert all(len(c.split()) <= 4 for c in ingest.chunk_text(long, 4))
    with pytest.raises(ValueError):
        ingest.chunk_text(long, 0)


def test_documents_to_kg_ids_and_provenance():
    files = ingest.document_files([TOY_DOCS])
    kg = ingest.documents_to_kg(files, licence="Apache-2.0", chunk_words=60, root=paths.REPO_ROOT)
    assert [s.id for s in kg.sources] == ["doc-station-operations", "doc-winter-procedures"]
    assert kg.sources[0].uri == "examples/toy-docs/station-operations.md"
    assert kg.sources[0].title == "Brennmoor station operations notes (fictional)"
    assert kg.chunks[0].id == "doc-station-operations.c001"
    assert all(len(c.text.split()) <= 60 and "\n" not in c.text for c in kg.chunks)
    again = ingest.documents_to_kg(files, licence="Apache-2.0", chunk_words=60)
    assert [c.id for c in again.chunks] == [c.id for c in kg.chunks]
    assert again.sources[0].uri == "station-operations.md"  # never an absolute path


def test_document_errors(tmp_path):
    with pytest.raises(ingest.IngestError, match="no such file"):
        ingest.document_files([tmp_path / "missing.md"])
    with pytest.raises(ingest.IngestError, match="no .md"):
        ingest.document_files([tmp_path])
    empty = tmp_path / "empty.md"
    empty.write_text("\n\n")
    with pytest.raises(ingest.IngestError, match="no text"):
        ingest.documents_to_kg([empty], licence="MIT", chunk_words=10)
    (tmp_path / "a b.md").write_text("one")
    (tmp_path / "a-b.txt").write_text("two")
    kg = ingest.documents_to_kg(
        ingest.document_files([tmp_path / "a b.md", tmp_path / "a-b.txt"]),
        licence="MIT",
        chunk_words=10,
    )
    assert [s.id for s in kg.sources] == ["doc-a-b", "doc-a-b-2"]


def test_build_engine_kg_merges():
    base = load_kg(TOY_KG)
    merged = ingest.build_engine_kg(
        EngineConfig(kg_path=TOY_KG, documents=(TOY_DOCS,), document_licence="Apache-2.0")
    )
    assert merged.id == base.id
    assert merged.version.startswith(f"{base.version}+documents.")
    assert len(merged.chunks) == len(base.chunks) + 6
    assert ingest.build_engine_kg(EngineConfig(kg_path=TOY_KG)) == base
    with pytest.raises(ingest.IngestError, match="cannot merge"):
        ingest.merge_graphs(base, base)


def test_ingest_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    assert ingest.main([str(paths.REPO_ROOT / "configs" / "toy-engine.toml")]) == 0
    (run_dir,) = (tmp_path / "engine").iterdir()
    kg = load_kg(run_dir / ingest.KG_FILE)
    report = json.loads((run_dir / ingest.REPORT_FILE).read_text())
    assert report["stored"]["content_hash"] == kg.content_hash()
    assert report["documents"] == [
        str(TOY_DOCS / "station-operations.md"),
        str(TOY_DOCS / "winter-procedures.md"),
    ]
    assert "ingested toy-brennmoor" in capsys.readouterr().out

    bad = tmp_path / "bad.toml"
    bad.write_text('name = "b"\nkind = "engine"\n[engine]\ndocuments = ["nope"]\n')
    assert ingest.main([str(bad)]) == 2
    assert "error:" in capsys.readouterr().err


def test_engine_config_requires_input():
    with pytest.raises(ValueError):
        run_config_from_dict({"name": "e", "kind": "engine"})
