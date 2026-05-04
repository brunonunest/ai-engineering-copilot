"""Central configuration for the ingestion side of this RAG project.

RAG systems have a few knobs that affect every later step: which source
document is ingested, how text is chunked, which embedding model creates
vectors, and where those vectors are stored. Keeping those values here makes
the rest of the code read like a pipeline instead of a pile of environment
lookups.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load local developer settings from .env before reading os.environ. In
# production or CI, real environment variables can provide the same values.
load_dotenv()

# Resolve all project-relative paths from the repository root, not from the
# shell's current working directory. That keeps commands predictable.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

# Embeddings turn text chunks into numeric vectors. The database schema uses
# the same dimension, so changing the model may also require changing VECTOR().
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536

# Batching keeps API calls efficient without sending the whole book at once.
EMBED_BATCH_SIZE = 96

# Chunk size and overlap are retrieval quality tradeoffs. Larger chunks preserve
# context, while overlap helps avoid losing an answer that crosses boundaries.
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 200
MIN_CHUNK_CHARS = 50

# Current portfolio scope: ingest one book PDF into the knowledge base.
PDF_PATH = os.environ.get("PDF_PATH", "data/AI Engineering.pdf")
BOOK_TITLE = os.environ.get("BOOK_TITLE", "AI Engineering")

# The docker-compose defaults match these values so a new developer can start
# Postgres locally without extra setup.
POSTGRES_USER = os.environ.get("POSTGRES_USER", "bookworm")
POSTGRES_PASSWORD = os.environ.get("POSTGRES_PASSWORD", "bookworm")
POSTGRES_DB = os.environ.get("POSTGRES_DB", "bookworm")
POSTGRES_HOST = os.environ.get("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.environ.get("POSTGRES_PORT", "5432")

# psycopg accepts a single DSN string, so downstream database helpers only need
# one connection value.
DB_DSN = (
    f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}"
    f"@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
)


def resolve_pdf_path() -> Path:
    """Return the configured PDF path as an absolute path."""
    p = Path(PDF_PATH)
    return p if p.is_absolute() else (PROJECT_ROOT / p)
