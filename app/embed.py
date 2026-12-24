"""Turns text into vectors with a small model that runs on this computer."""
from fastembed import TextEmbedding

from app import config


class Embedder:
    def __init__(self):
        self.model = TextEmbedding(config.EMBED_MODEL, cache_dir=str(config.MODEL_CACHE))

    def passages(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.passage_embed(texts)]

    def query(self, text: str) -> list[float]:
        # The model was trained with a special prefix on questions; query_embed handles that
        return next(iter(self.model.query_embed(text))).tolist()
