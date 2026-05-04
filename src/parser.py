"""PDF parsing utilities for the first step of the RAG ingestion pipeline.

The retriever cannot work directly with a PDF file. We first turn the PDF into
page-level markdown so later stages can clean the text, split it into chunks,
and attach source metadata that can be shown with retrieved answers.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf4llm


def pdf_to_markdown(pdf_path: str | Path) -> list[dict]:
    """Convert a PDF to a list of per-page dicts: {"page": int, "text": str}.

    Uses pymupdf4llm's page_chunks mode so we retain page numbers for
    downstream metadata. Page numbers are important in RAG because they let a
    future answer cite where supporting context came from.
    """
    raw = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    pages: list[dict] = []
    for i, entry in enumerate(raw):
        # pymupdf4llm normally returns dicts in page_chunks mode, but this
        # fallback keeps the parser tolerant if the library shape changes.
        if isinstance(entry, dict):
            text = entry.get("text", "")
            meta = entry.get("metadata", {}) or {}
            # Prefer the parser's page metadata and fall back to loop position.
            page_num = meta.get("page") or entry.get("page") or (i + 1)
        else:
            text = str(entry)
            page_num = i + 1
        pages.append({"page": int(page_num), "text": text})
    return pages
