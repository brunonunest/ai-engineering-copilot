-- BookWorm — Level 1 schema
-- Runs automatically on first container start via docker-entrypoint-initdb.d

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

CREATE TABLE IF NOT EXISTS document_chunks (
    id             UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    book_title     TEXT NOT NULL,
    metadata       JSONB NOT NULL DEFAULT '{}'::jsonb,
    chunk_text     TEXT NOT NULL,
    embedding      VECTOR(1536),
    keyword_search TSVECTOR
);

-- Dense retrieval: HNSW over cosine distance
CREATE INDEX IF NOT EXISTS document_chunks_embedding_hnsw
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops);

-- Sparse retrieval: GIN over tsvector
CREATE INDEX IF NOT EXISTS document_chunks_keyword_gin
    ON document_chunks
    USING GIN (keyword_search);

-- Auto-populate keyword_search whenever chunk_text is written.
CREATE OR REPLACE FUNCTION document_chunks_tsv_trigger()
RETURNS trigger AS $$
BEGIN
    NEW.keyword_search := to_tsvector('english', COALESCE(NEW.chunk_text, ''));
    RETURN NEW;
END
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS document_chunks_tsv_update ON document_chunks;
CREATE TRIGGER document_chunks_tsv_update
BEFORE INSERT OR UPDATE OF chunk_text ON document_chunks
FOR EACH ROW EXECUTE FUNCTION document_chunks_tsv_trigger();
