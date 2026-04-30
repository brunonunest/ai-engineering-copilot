from __future__ import annotations

from pathlib import Path

import pymupdf4llm


def pdf_to_markdown(pdf_path: str | Path) -> list[dict]:
    """Convert a PDF to a list of per-page dicts: {"page": int, "text": str}.

    Uses pymupdf4llm's page_chunks mode so we retain page numbers for
    downstream metadata.
    """
    raw = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    pages: list[dict] = []
    for i, entry in enumerate(raw):
        if isinstance(entry, dict):
            text = entry.get("text", "")
            meta = entry.get("metadata", {}) or {}
            page_num = meta.get("page") or entry.get("page") or (i + 1)
        else:
            text = str(entry)
            page_num = i + 1
        pages.append({"page": int(page_num), "text": text})
    return pages
