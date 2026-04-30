import json
from typing import Iterable

import psycopg

from .config import DB_DSN

_INSERT_SQL = """
INSERT INTO document_chunks (book_title, metadata, chunk_text, embedding)
VALUES (%s, %s::jsonb, %s, %s::vector)
"""


def get_conn() -> psycopg.Connection:
    return psycopg.connect(DB_DSN)


def _vector_literal(vec: list[float]) -> str:
    # pgvector accepts the textual form "[0.1,0.2,...]"
    return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"


def insert_chunks(
    conn: psycopg.Connection,
    rows: Iterable[tuple[str, dict, str, list[float]]],
) -> int:
    """Insert (book_title, metadata, chunk_text, embedding) tuples.

    The keyword_search tsvector is populated by the DB trigger defined in
    db/init.sql — we do not write to it here.
    """
    params = [
        (book_title, json.dumps(metadata), chunk_text, _vector_literal(embedding))
        for book_title, metadata, chunk_text, embedding in rows
    ]
    if not params:
        return 0
    with conn.cursor() as cur:
        cur.executemany(_INSERT_SQL, params)
    conn.commit()
    return len(params)
