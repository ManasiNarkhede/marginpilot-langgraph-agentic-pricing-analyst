"""Text embeddings for the knowledge store. The model loads on first use, on CPU."""

from functools import lru_cache
from typing import Protocol

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIMENSION = 384
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "  # recommended for bge queries


class Embedder(Protocol):
    def embed(self, texts: list[str], *, query: bool = False) -> np.ndarray:
        """Unit-length vectors, one row per text."""


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = MODEL_NAME):
        from sentence_transformers import SentenceTransformer  # heavy import, only when embeddings are needed

        self.model = SentenceTransformer(model_name, device="cpu")

    def embed(self, texts: list[str], *, query: bool = False) -> np.ndarray:
        inputs = [QUERY_INSTRUCTION + t for t in texts] if query else texts
        return self.model.encode(inputs, normalize_embeddings=True, convert_to_numpy=True)


@lru_cache
def default_embedder() -> Embedder:
    return SentenceTransformerEmbedder()
