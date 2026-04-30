from __future__ import annotations

import json
from typing import Iterable
from uuid import UUID

import psycopg

from .config import DB_DSN

_UPSERT_BOOK_SQL = """
INSERT INTO books (title)
VALUES (%s)
ON CONFLICT (title) DO UPDATE SET updated_at = now()
RETURNING id
"""

_INSERT_CHUNK_SQL = """
INSERT INTO document_chunks (book_id, metadata, chunk_text, embedding)
VALUES (%s, %s::jsonb, %s, %s::vector)
"""


def get_conn() -> psycopg.Connection:
    return psycopg.connect(DB_DSN)


def upsert_book(conn: psycopg.Connection, title: str) -> UUID:
    """Return the UUID for `title`, creating the row if it doesn't exist."""
    with conn.cursor() as cur:
        cur.execute(_UPSERT_BOOK_SQL, (title,))
        row = cur.fetchone()
    conn.commit()
    if row is None:
        raise RuntimeError(f"failed to upsert book: {title}")
    return row[0]


def _vector_literal(vec: list[float]) -> str:
    # pgvector accepts the textual form "[0.1,0.2,...]"
    return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"


def insert_chunks(
    conn: psycopg.Connection,
    book_id: UUID,
    rows: Iterable[tuple[dict, str, list[float]]],
) -> int:
    """Insert (metadata, chunk_text, embedding) tuples for a single book.

    keyword_search and updated_at are populated by triggers in db/init.sql.
    """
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
