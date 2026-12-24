"""Shared test parts: a tiny three-passage index and a stand-in embedder.
No API key, no internet and no downloaded model are needed."""
import pytest

from app.ingest import build_index
from app.search import Searcher, tokens

CHUNKS = [
    {"doc_id": "leave", "page": 2, "text": "In first year of service 25 days / 185 hours.\nIn second year of service 26 days."},
    {"doc_id": "leave", "page": 4, "text": "You are also entitled to 8 bank holidays."},
    {"doc_id": "expenses", "page": 3, "text": "All employees must retain original receipts for 3 years."},
]
WORDS = sorted({w for c in CHUNKS for w in tokens(c["text"])})


class WordCountEmbedder:
    """One number per known word. Enough to test the plumbing, not the meaning."""

    def query(self, text):
        found = tokens(text)
        return [0.01 + found.count(w) for w in WORDS]

    def passages(self, texts):
        return [self.query(t) for t in texts]


@pytest.fixture(scope="session")
def searcher(tmp_path_factory):
    folder = tmp_path_factory.mktemp("index")
    build_index(CHUNKS, WordCountEmbedder(), folder)
    yield Searcher(folder, WordCountEmbedder())
