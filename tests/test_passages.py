from __future__ import annotations

import pytest

from ragdoll import paths
from ragdoll.passages import PassageError, chapter_number, passages, positioned_graph

BOOK = paths.REPO_ROOT / "examples" / "books" / "peter-pan" / "peter-pan.txt"

TEXT = """\
Title: The Small Book

*** START OF THE PROJECT GUTENBERG EBOOK THE SMALL BOOK ***

Contents

 Chapter I. ONE
 Chapter II. TWO

Chapter I.
ONE

Mr. Fen came in. “Sit down,” he said. “Now.”
He sat.

Next paragraph here.

Chapter II.
TWO

The end came.

*** END OF THE PROJECT GUTENBERG EBOOK THE SMALL BOOK ***

Licence text.
"""


def test_chapter_numbers():
    assert [chapter_number(t) for t in ("4", "IV", "xvii", "XC")] == [4, 4, 17, 90]
    assert chapter_number("IIII") is None


def test_passages_know_section_and_lines():
    title, found = passages(TEXT, 100)
    assert title == "The Small Book"
    rows = [(p.section, p.chapter, p.first_line, p.last_line, t) for p, t in found]
    # The contents entries hold no text and vanish; "Contents" itself is front matter.
    one = "Mr. Fen came in. “Sit down,” he said. “Now.” He sat. Next paragraph here."
    assert rows[-2:] == [
        ("Chapter I. ONE", 1, 13, 16, one),
        ("Chapter II. TWO", 2, 21, 21, "The end came."),
    ]
    assert not any("Licence" in t or "START OF" in t for _, t in found)


def test_long_paragraphs_are_cut_at_sentence_ends():
    _, found = passages(TEXT, 7)
    texts = [t for p, t in found if p.chapter == 1]
    assert texts == [
        "Mr. Fen came in.",
        "“Sit down,” he said. “Now.” He sat.",
        "Next paragraph here.",
    ]
    assert found[-3][0].first_line == 13 and found[-3][0].last_line == 14


def test_a_sentence_that_mentions_a_chapter_is_no_heading():
    text = "# Doc\n\nWe read\nchapter 4 today and it was long.\n\n## Part\n\nMore.\n"
    _, found = passages(text, 50)
    assert [p.section for p, _ in found] == ["Doc", "Part"]


def test_positioned_graph_and_errors(tmp_path):
    path = tmp_path / "small.txt"
    path.write_text(TEXT)
    kg = positioned_graph([path], licence="Apache-2.0", chunk_words=100, root=tmp_path)
    assert (kg.sources[0].title, kg.sources[0].uri) == ("The Small Book", "small.txt")
    assert kg.chunks[0].id == "doc-small.c001"
    path.write_text("\n\n")
    with pytest.raises(PassageError, match="no text"):
        positioned_graph([path], licence="Apache-2.0", chunk_words=100)


def test_the_book_has_its_seventeen_chapters():
    kg = positioned_graph([BOOK], licence="x", chunk_words=120)
    assert sorted({c.place.chapter for c in kg.chunks if c.place.chapter}) == list(range(1, 18))
    lines = BOOK.read_text(encoding="utf-8").splitlines()
    for chunk in kg.chunks:
        shown = " ".join(lines[chunk.place.first_line - 1 : chunk.place.last_line]).split()
        words = chunk.text.split()
        assert words[0] in shown and words[-1] in shown and len(words) <= 120
        assert set(words) <= set(shown)
