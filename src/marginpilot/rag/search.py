"""Hybrid search over the knowledge store: vector similarity and full-text rank, fused with reciprocal rank
fusion. Passages below a minimum similarity are dropped, so an unrelated question returns nothing."""

import pandas as pd

from marginpilot import warehouse
from marginpilot.rag.embeddings import Embedder, default_embedder
from marginpilot.rag.store import to_pgvector

RRF_K = 60
MIN_SIMILARITY = 0.6  # cosine similarity for bge-small; tune on the evaluation set
TOP_K = 4

# Keyword query: the question's stemmed words joined with OR, so a passage matching some of them still ranks
# (an AND query rarely matches anything for a natural-language question).
CANDIDATES_SQL = """
SELECT doc, section, content,
       1 - (embedding <=> %(vector)s::vector) AS similarity,
       ts_rank_cd(
           tsv, replace(plainto_tsquery('english', %(text)s)::text, ' & ', ' | ')::tsquery
       ) AS keyword_rank
FROM kb_chunks
"""


def search(
    question: str, embedder: Embedder | None = None, k: int = TOP_K, min_similarity: float = MIN_SIMILARITY
) -> pd.DataFrame:
    """Best passages for the question: doc, section, content, similarity, score."""
    vector = (embedder or default_embedder()).embed([question], query=True)[0]
    candidates = warehouse.query(CANDIDATES_SQL, {"vector": to_pgvector(vector), "text": question})
    return fuse(candidates, k=k, min_similarity=min_similarity)


def fuse(candidates: pd.DataFrame, k: int = TOP_K, min_similarity: float = MIN_SIMILARITY) -> pd.DataFrame:
    """Reciprocal rank fusion of the vector and keyword rankings, keeping relevant passages only."""
    df = candidates.copy()
    df["score"] = 1 / (RRF_K + df.similarity.rank(ascending=False))
    keyword_hit = df.keyword_rank > 0
    df.loc[keyword_hit, "score"] += 1 / (RRF_K + df.loc[keyword_hit, "keyword_rank"].rank(ascending=False))
    relevant = df[df.similarity >= min_similarity]
    return relevant.sort_values("score", ascending=False).head(k).reset_index(drop=True)
