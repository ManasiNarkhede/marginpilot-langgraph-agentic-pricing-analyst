"""Split the markdown knowledge base into chunks, embed them and load them into pgvector.

Usage (after the data loader has created the reader role):
    uv run --env-file .env python -m marginpilot.rag.store
"""

import re
from dataclasses import dataclass
from pathlib import Path

import psycopg

from marginpilot.config import get_settings
from marginpilot.db import connect
from marginpilot.rag.embeddings import Embedder, default_embedder

SCHEMA = Path(__file__).with_name("schema.sql")
MAX_CHARS = 1200


@dataclass(frozen=True)
class Chunk:
    doc: str
    section: str
    content: str


def chunk_markdown(doc: str, text: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    """One chunk per '## ' section; long sections are split on paragraph boundaries."""
    chunks = []
    for block in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
        heading, _, body = block.partition("\n")
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        current = ""
        for paragraph in paragraphs:
            if current and len(current) + len(paragraph) > max_chars:
                chunks.append(Chunk(doc, heading.strip(), current))
                current = ""
            current = f"{current}\n\n{paragraph}".strip()
        if current:
            chunks.append(Chunk(doc, heading.strip(), current))
    return chunks


def load_knowledge(directory: Path | None = None) -> list[Chunk]:
    directory = directory or Path(get_settings().knowledge_dir)
    return [
        chunk
        for path in sorted(directory.glob("*.md"))
        for chunk in chunk_markdown(path.stem, path.read_text("utf-8"))
    ]


def ingest(conn: psycopg.Connection, chunks: list[Chunk], embedder: Embedder) -> int:
    """Replace the store's contents with the given chunks, in one transaction."""
    vectors = embedder.embed([f"{c.section}\n{c.content}" for c in chunks])
    with conn.transaction():
        conn.execute(SCHEMA.read_text(encoding="utf-8"))
        conn.execute("TRUNCATE kb_chunks RESTART IDENTITY")
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO kb_chunks (doc, section, content, embedding) VALUES (%s, %s, %s, %s::vector)",
                [(c.doc, c.section, c.content, to_pgvector(v)) for c, v in zip(chunks, vectors, strict=True)],
            )
    return len(chunks)


def to_pgvector(vector) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vector) + "]"


def main() -> None:
    chunks = load_knowledge()
    with connect(autocommit=True) as conn:
        count = ingest(conn, chunks, default_embedder())
    print(f"Loaded {count} chunks from {len({c.doc for c in chunks})} documents into kb_chunks.")


if __name__ == "__main__":
    main()
