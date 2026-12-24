import re

import pytest
from pypdf import PdfReader

from app import config
from app.ingest import make_chunks, split_words
from app.search import fuse


def test_split_words_overlaps_and_loses_nothing():
    text = " ".join(str(n) for n in range(25))
    pieces = split_words(text, size=10, overlap=3)
    assert [p.split()[0] for p in pieces] == ["0", "7", "14", "21"][:len(pieces)]
    assert set(" ".join(pieces).split()) == set(text.split())
    assert split_words("", 10, 3) == []


def test_our_page_numbers_match_the_ones_printed_on_the_pages():
    checked = 0
    for pdf in config.PDF_DIR.glob("*.pdf"):
        for number, page in enumerate(PdfReader(pdf).pages, start=1):
            printed = re.search(r"Page (\d+) of \d+", page.extract_text())
            if printed:
                assert int(printed[1]) == number, pdf.name
                checked += 1
    assert checked > 50


def test_chunks_are_clean_and_come_from_every_document():
    chunks = make_chunks(config.PDF_DIR)
    assert {c["doc_id"] for c in chunks} == {p.stem for p in config.PDF_DIR.glob("*.pdf")}
    assert not any("Uncontrolled when printed" in c["text"] or "....." in c["text"] for c in chunks)
    assert max(len(c["text"].split()) for c in chunks) <= config.CHUNK_WORDS


def test_fuse_prefers_passages_found_by_both_searches():
    ranked = fuse([[1, 2, 3], [4, 2, 5]], k=60)
    assert ranked[0][0] == 2
    assert ranked[0][1] == pytest.approx(2 / 62)


@pytest.mark.parametrize("method", ["keyword", "vector", "hybrid"])
def test_each_search_finds_the_right_passage(searcher, method):
    top = searcher.search("How long must employees retain receipts?", method)[0]
    assert (top["doc_id"], top["page"]) == ("expenses", 3)


def test_keyword_search_returns_nothing_when_no_word_matches(searcher):
    assert searcher.search("cryptocurrency", "keyword") == []
