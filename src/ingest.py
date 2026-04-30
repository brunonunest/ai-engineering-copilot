import logging
import sys

from . import cleaner, chunker, db, embedder, parser
from .config import BOOK_TITLE, EMBED_BATCH_SIZE, resolve_pdf_path

log = logging.getLogger("bookworm.ingest")


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        stream=sys.stdout,
    )


def run() -> None:
    _setup_logging()

    pdf_path = resolve_pdf_path()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    log.info("parsing PDF: %s", pdf_path)
    pages = parser.pdf_to_markdown(pdf_path)
    log.info("parsed %d pages", len(pages))

    log.info("cleaning page markdown")
    cleaned_pages = [
        {"page": p["page"], "text": cleaner.clean_markdown(p["text"])}
        for p in pages
    ]

    log.info("chunking pages (size=%d, overlap=%d)",
             chunker.CHUNK_SIZE, chunker.CHUNK_OVERLAP)
    chunks = chunker.chunk_pages(cleaned_pages, BOOK_TITLE)
    log.info("produced %d chunks", len(chunks))
    if not chunks:
        log.warning("no chunks produced — nothing to ingest")
        return

    conn = db.get_conn()
    try:
        book_id = db.upsert_book(conn, BOOK_TITLE)
        log.info("book registered: id=%s title=%s", book_id, BOOK_TITLE)

        total = len(chunks)
        num_batches = (total + EMBED_BATCH_SIZE - 1) // EMBED_BATCH_SIZE
        inserted = 0

        for b in range(num_batches):
            start = b * EMBED_BATCH_SIZE
            end = min(start + EMBED_BATCH_SIZE, total)
            batch = chunks[start:end]
            log.info("embedding batch %d/%d (%d chunks)", b + 1, num_batches, len(batch))

            vectors = embedder.embed_batch([c.text for c in batch])

            rows = (
                (
                    {
                        "chapter": c.metadata.get("chapter"),
                        "page": c.metadata.get("page"),
                        "is_reference": c.metadata.get("is_reference", False),
                    },
                    c.text,
                    v,
                )
                for c, v in zip(batch, vectors)
            )
            written = db.insert_chunks(conn, book_id, rows)
            inserted += written
            log.info("inserted batch %d/%d (running total: %d/%d)",
                     b + 1, num_batches, inserted, total)
    finally:
        conn.close()

    log.info("ingestion complete: %d chunks", inserted)


if __name__ == "__main__":
    run()
