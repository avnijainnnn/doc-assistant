"""Step 2: find passages. Three ways: keyword, vector and hybrid."""
import json
import re
from pathlib import Path

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

from app import config
from app.ingest import COLLECTION, searchable

STOPWORDS = set("""a an and any are as at be by can do does for from get have how i if in is it many
me much my of on or that the there this to was what when where which who will with you your""".split())


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def fuse(rankings: list[list[int]], k: int = config.RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: a passage scores 1/(k + rank) in each list it appears in."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, start=1):
            scores[i] = scores.get(i, 0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


class Searcher:
    def __init__(self, index_dir: Path, embedder):
        self.chunks = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        self.bm25 = BM25Okapi([tokens(searchable(c)) for c in self.chunks])
        # The web server answers from several threads, hence the extra flag
        self.db = QdrantClient(path=str(index_dir / "qdrant"), force_disable_check_same_thread=True)
        self.embedder = embedder

    def keyword(self, question: str, n: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokens(question))
        best = sorted(range(len(scores)), key=lambda i: -scores[i])[:n]
        return [(i, float(scores[i])) for i in best if scores[i] > 0]

    def vector(self, question: str, n: int) -> list[tuple[int, float]]:
        hits = self.db.query_points(COLLECTION, query=self.embedder.query(question), limit=n).points
        return [(hit.id, hit.score) for hit in hits]

    def hybrid(self, question: str, n: int) -> list[tuple[int, float]]:
        found = [self.keyword(question, config.CANDIDATES), self.vector(question, config.CANDIDATES)]
        return fuse([[i for i, _ in ranking] for ranking in found])[:n]

    def search(self, question: str, method: str, n: int = config.TOP_K) -> list[dict]:
        find = {"keyword": self.keyword, "vector": self.vector, "hybrid": self.hybrid}[method]
        return [{**self.chunks[i], "score": round(score, 4)} for i, score in find(question, n)]
