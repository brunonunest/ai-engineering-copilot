"""Database helpers for storing the RAG knowledge base in Postgres/pgvector.

The ingestion pipeline writes one row per text chunk. Each row keeps the chunk
text, lightweight metadata for citations/filters, and the embedding vector used
for semantic retrieval.
"""

from __future__ import annotations

import json
from typing import Iterable
from uuid import UUID

import psycopg

from .config import DB_DSN

# The book title is the natural key for this portfolio project: re-ingesting
# the same book reuses the same book row and refreshes updated_at.
_UPSERT_BOOK_SQL = """
INSERT INTO books (title)
VALUES (%s)
ON CONFLICT (title) DO UPDATE SET updated_at = now()
RETURNING id
"""

# document_chunks is append-only from the ingestion script's perspective. The
# database triggers in db/init.sql derive keyword_search and timestamps.
_INSERT_CHUNK_SQL = """
INSERT INTO document_chunks (book_id, metadata, chunk_text, embedding)
VALUES (%s, %s::jsonb, %s, %s::vector)
"""


def get_conn() -> psycopg.Connection:
    """Open a database connection using the DSN from project config."""
    return psycopg.connect(DB_DSN)


def upsert_book(conn: psycopg.Connection, title: str) -> UUID:
    """Return the UUID for `title`, creating the row if needed."""
    with conn.cursor() as cur:
        cur.execute(_UPSERT_BOOK_SQL, (title,))
        row = cur.fetchone()
    conn.commit()
    if row is None:
        raise RuntimeError(f"failed to upsert book: {title}")
    return row[0]


def _vector_literal(vec: list[float]) -> str:
    # pgvector accepts the textual form "[0.1,0.2,...]". Formatting to a fixed
    # precision keeps SQL payloads smaller while preserving enough signal for
    # retrieval ranking.
    return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"


def insert_chunks(
    conn: psycopg.Connection,
    book_id: UUID,
    rows: Iterable[tuple[dict, str, list[float]]],
) -> int:
    """Insert (metadata, chunk_text, embedding) tuples for a single book.

    keyword_search and updated_at are populated by triggers in db/init.sql, so
    Python only sends the source fields it owns.
    """
    # Materialize rows before executemany so we can cheaply return the inserted
    # count and skip the database call entirely when there is nothing to write.
    params = [
        (str(book_id), json.dumps(metadata), chunk_text, _vector_literal(embedding))
        for metadata, chunk_text, embedding in rows
    ]
    if not params:
        return 0
    with conn.cursor() as cur:
        cur.executemany(_INSERT_CHUNK_SQL, params)
    conn.commit()
    return len(params)
