-- BookWorm - Level 1 schema
-- Runs automatically on first container start via docker-entrypoint-initdb.d.
-- This schema stores the "knowledge base" side of RAG: source text chunks,
-- metadata for citations/filters, vectors for semantic search, and a keyword
-- index for sparse search.

-- pgvector adds VECTOR columns and approximate-nearest-neighbor indexes.
CREATE EXTENSION IF NOT EXISTS vector;

-- uuid-ossp lets Postgres create stable IDs without Python generating them.
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Shared trigger: stamps updated_at on every UPDATE.
CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS trigger AS $$
BEGIN
    NEW.updated_at := now();
    RETURN NEW;
END
$$ LANGUAGE plpgsql;

-- One row per source book. Title is the natural key for upsert-on-ingest.
CREATE TABLE IF NOT EXISTS books (
    id         UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    title      TEXT UNIQUE NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

DROP TRIGGER IF EXISTS books_set_updated_at ON books;
CREATE TRIGGER books_set_updated_at
BEFORE UPDATE ON books
FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- Per-chunk row. book_id is the only book identity; title lives on books.
-- RAG retrieval returns chunks, not whole PDFs, so this table is the main
-- searchable unit for future question-answering.
CREATE TABLE IF NOT EXISTS document_chunks (
    id             UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    book_id        UUID NOT NULL REFERENCES books(id) ON DELETE CASCADE,
    metadata       JSONB NOT NULL DEFAULT '{}'::jsonb,
    chunk_text     TEXT NOT NULL,
    embedding      VECTOR(1536),
    keyword_search TSVECTOR,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS document_chunks_book_id_idx
    ON document_chunks (book_id);

-- Dense retrieval: HNSW over cosine distance.
-- A user question can be embedded with the same model and compared against
-- this index to find semantically similar chunks.
CREATE INDEX IF NOT EXISTS document_chunks_embedding_hnsw
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops);

-- Sparse retrieval: GIN over tsvector.
-- Keyword search is useful when exact terms, names, or acronyms matter more
-- than semantic similarity.
CREATE INDEX IF NOT EXISTS document_chunks_keyword_gin
    ON document_chunks
    USING GIN (keyword_search);

-- Auto-populate keyword_search whenever chunk_text is written.
-- Keeping this in the database prevents Python ingestion code from forgetting
-- to maintain the sparse-search index source.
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

DROP TRIGGER IF EXISTS document_chunks_set_updated_at ON document_chunks;
CREATE TRIGGER document_chunks_set_updated_at
BEFORE UPDATE ON document_chunks
FOR EACH ROW EXECUTE FUNCTION set_updated_at();
