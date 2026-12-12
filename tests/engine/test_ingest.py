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


PROCEDURE_DOC = """# Filter house notes (fictional)

The filter house has two sand filters.

## Procedure: Backwash sand filter F2

Before you start: Filter F1 is in service; the backwash tank is full.

1. Close the outlet valve of filter F2.
2. Read the differential pressure gauge.
   If the pressure is above 40 kPa, go to step 3.
   Otherwise, go to step 5.
3. Open the backwash valve for ten minutes.
4. Close the backwash valve. Then go to step 2.
5. Reopen the outlet valve of filter F2.

Backwash water goes to the settling lagoon.

## Procedure: Isolate the filter house

1. Stop both feed pumps. If the lagoon is full, go to step 3. Otherwise, go to step 2.
2. Open the bypass. The procedure ends here.
3) Call the duty engineer.

## Daily checks

Look at the gauges every morning.
"""


def test_procedures_are_extracted_from_markdown(tmp_path):
    from ragdoll.context import ContextBundle, serialize_context

    doc = tmp_path / "filter-house.md"
    doc.write_text(PROCEDURE_DOC)
    kg = ingest.documents_to_kg([doc], licence="Apache-2.0", chunk_words=60)
    backwash, isolate = kg.procedures
    assert backwash.id == "doc-filter-house.p01" and backwash.name == "Backwash sand filter F2"
    assert backwash.sources == ("doc-filter-house",)
    assert backwash.preconditions == ("Filter F1 is in service", "the backwash tank is full")
    steps = {s.id.rsplit(".", 1)[1]: s for s in backwash.steps}
    assert steps["s02"].text == "Read the differential pressure gauge."
    assert [(t.to[-3:], t.when) for t in steps["s02"].next] == [
        ("s03", "the pressure is above 40 kPa"),
        ("s05", "otherwise"),
    ]
    assert steps["s04"].text == "Close the backwash valve."
    assert [(t.to[-3:], t.when) for t in steps["s04"].next] == [("s02", None)]
    assert [t.to[-3:] for t in steps["s01"].next] == ["s02"] and steps["s05"].next == ()
    assert isolate.steps[1].next == ()  # "The procedure ends here."
    assert [t.when for t in isolate.steps[0].next] == ["the lagoon is full", "otherwise"]
    rendered = serialize_context(ContextBundle.from_graph(kg, [backwash.id]))
    assert "If the pressure is above 40 kPa: go to [doc-filter-house.p01.s03]" in rendered
    # Procedure sections leave the chunks; their other paragraphs stay.
    text = " ".join(c.text for c in kg.chunks)
    assert "settling lagoon" in text and "every morning" in text
    assert "outlet valve" not in text and "feed pumps" not in text


@pytest.mark.parametrize(
    ("section", "message"),
    [
        ("Some words only.", "no numbered steps"),
        ("1. First.\n3. Third.", "numbered 1 to 2"),
        ("1. First. Then go to step 7.\n2. Second.", "not valid"),
        ("1. First. If hot, go to step 2. Then go to step 2.\n2. Second.", "mixes"),
        ("1. First. Go to step 2. The procedure ends here.\n2. Second.", "both ends"),
        ("1. First. The procedure ends here.\n2. Never reached.", "unreachable"),
    ],
)
def test_malformed_procedures_are_errors(tmp_path, section, message):
    doc = tmp_path / "bad.md"
    doc.write_text(f"# Bad\n\n## Procedure: Do it\n\n{section}\n")
    with pytest.raises(ingest.IngestError, match=message):
        ingest.documents_to_kg([doc], licence="Apache-2.0", chunk_words=60)


def test_a_document_of_procedures_only(tmp_path):
    doc = tmp_path / "only.md"
    doc.write_text("## Procedure: Vent the line\n\n1. Open the vent.\n2. Close the vent.\n")
    kg = ingest.documents_to_kg([doc], licence="Apache-2.0", chunk_words=60)
    assert len(kg.procedures) == 1 and kg.chunks == ()
