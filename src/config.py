import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536
EMBED_BATCH_SIZE = 96

CHUNK_SIZE = 2000
CHUNK_OVERLAP = 200
MIN_CHUNK_CHARS = 50

PDF_PATH = os.environ.get("PDF_PATH", "data/AI Engineering.pdf")
BOOK_TITLE = os.environ.get("BOOK_TITLE", "AI Engineering")

POSTGRES_USER = os.environ.get("POSTGRES_USER", "bookworm")
POSTGRES_PASSWORD = os.environ.get("POSTGRES_PASSWORD", "bookworm")
POSTGRES_DB = os.environ.get("POSTGRES_DB", "bookworm")
POSTGRES_HOST = os.environ.get("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.environ.get("POSTGRES_PORT", "5432")

DB_DSN = (
    f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}"
    f"@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
)


def resolve_pdf_path() -> Path:
    p = Path(PDF_PATH)
    return p if p.is_absolute() else (PROJECT_ROOT / p)
