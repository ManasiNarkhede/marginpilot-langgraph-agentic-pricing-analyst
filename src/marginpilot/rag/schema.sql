-- Policy knowledge store. Exact vector search is fine at this size; add an HNSW index when it grows.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS kb_chunks (
    id        serial PRIMARY KEY,
    doc       text        NOT NULL,
    section   text        NOT NULL,
    content   text        NOT NULL,
    embedding vector(384) NOT NULL,
    tsv       tsvector GENERATED ALWAYS AS (to_tsvector('english', section || ' ' || content)) STORED
);
CREATE INDEX IF NOT EXISTS kb_chunks_tsv_idx ON kb_chunks USING gin (tsv);

-- The agent reads the store as the read-only role created by the data loader.
GRANT SELECT ON kb_chunks TO mp_reader;
