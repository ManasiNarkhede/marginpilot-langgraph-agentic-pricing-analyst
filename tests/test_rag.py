import re
import zlib

import numpy as np
import pandas as pd
import pytest

from marginpilot.rag import search as rag
from marginpilot.rag.embeddings import DIMENSION
from marginpilot.rag.store import SCHEMA, chunk_markdown, ingest, load_knowledge
from marginpilot.tools import search_policies
from marginpilot.tools.policy_tool import NOT_FOUND, REFERENCE_ONLY


class WordHashEmbedder:
    """Deterministic bag-of-words embedder: texts sharing words get similar vectors. No model download."""

    def embed(self, texts: list[str], *, query: bool = False) -> np.ndarray:
        vectors = np.zeros((len(texts), DIMENSION))
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]{4,}", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % DIMENSION] += 1
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)


def test_chunks_follow_sections_and_split_long_ones():
    text = "# Title\n\n## First\nShort text.\n\n## Second\n" + "\n\n".join(["x" * 500] * 3)
    chunks = chunk_markdown("doc", text, max_chars=1200)
    assert [(c.section, len(c.content)) for c in chunks] == [("First", 11), ("Second", 1002), ("Second", 500)]


def test_knowledge_base_loads():
    chunks = load_knowledge()
    assert len({c.doc for c in chunks}) == 9
    assert ("pricing_policy", "Discount limits by brand tier") in {(c.doc, c.section) for c in chunks}
    assert all(c.content for c in chunks)


def test_fusion_lets_keywords_break_close_vector_ties_and_drops_irrelevant():
    candidates = pd.DataFrame(
        {
            "doc": ["segments", "pricing", "weather"],
            "section": ["a", "b", "c"],
            "content": ["", "", ""],
            "similarity": [0.68, 0.67, 0.30],
            "keyword_rank": [0.0, 0.4, 0.0],
        }
    )
    fused = rag.fuse(candidates, k=4, min_similarity=0.6)
    assert list(fused.doc) == ["pricing", "segments"]


def test_policy_tool_returns_cited_passages_with_their_numbers(monkeypatch):
    passage = pd.DataFrame(
        {
            "doc": ["pricing_policy"],
            "section": ["Discount limits"],
            "content": ["Budget up to 20%; above 60% invalid."],
            "similarity": [0.8],
            "keyword_rank": [0.2],
            "score": [0.03],
        }
    )
    monkeypatch.setattr(rag, "search", lambda question: passage)
    message = search_policies.invoke(
        {"type": "tool_call", "id": "1", "name": "search_policies", "args": {"question": "q"}}
    )

    assert "pricing_policy#Discount limits" in message.content
    assert REFERENCE_ONLY in message.content
    assert {20.0, 60.0} <= set(message.artifact["numbers"])


def test_policy_tool_reports_when_nothing_is_relevant(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda question: pd.DataFrame())
    message = search_policies.invoke(
        {"type": "tool_call", "id": "1", "name": "search_policies", "args": {"question": "q"}}
    )
    assert NOT_FOUND in message.content


@pytest.fixture
def knowledge_store(db):
    """Ingest the knowledge base with the hashing embedder; restore the existing store afterwards."""
    db.execute(SCHEMA.read_text(encoding="utf-8"))  # creates the table if it does not exist yet
    db.execute("CREATE TEMP TABLE kb_backup AS SELECT doc, section, content, embedding FROM kb_chunks")
    ingest(db, load_knowledge(), WordHashEmbedder())
    yield
    with db.transaction():
        db.execute("TRUNCATE kb_chunks RESTART IDENTITY")
        db.execute("INSERT INTO kb_chunks (doc, section, content, embedding) SELECT * FROM kb_backup")
        db.execute("DROP TABLE kb_backup")


@pytest.mark.usefixtures("knowledge_store")
def test_hybrid_search_in_postgres():
    """Plumbing check (SQL, vector cast, keyword rank, fusion). Retrieval quality and the off-topic threshold
    depend on the real embedding model and are checked in the evaluation suite."""
    found = rag.search(
        "Discounts above 30% need approval from the commercial director",
        WordHashEmbedder(),
        min_similarity=0.2,
    )
    assert (found.iloc[0].doc, found.iloc[0].section) == ("pricing_policy", "Discount limits by brand tier")
    assert found.iloc[0].keyword_rank > 0
    assert found.keyword_rank.gt(0).sum() > 1  # OR semantics: partial matches rank too
