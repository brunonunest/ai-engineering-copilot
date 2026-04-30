from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from .config import CHUNK_OVERLAP, CHUNK_SIZE, MIN_CHUNK_CHARS

# This PDF (and most O'Reilly books) uses non-uniform header levels: chapter
# titles can land at any of h1-h6 depending on the PDF rendering pass. Capture
# all six and resolve the topmost present level to "chapter" downstream.
_HEADERS_TO_SPLIT_ON = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
    ("####", "h4"),
    ("#####", "h5"),
    ("######", "h6"),
]
_HEADER_KEYS = ("h1", "h2", "h3", "h4", "h5", "h6")
_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|_)")

# Chapters that hold reference / front-matter / back-matter content rather
# than substantive prose. Tagged so retrieval can filter them out.
_REFERENCE_CHAPTER_PATTERNS: tuple[re.Pattern, ...] = (
    re.compile(r"^Index$", re.IGNORECASE),
    re.compile(r"^Table of Contents$", re.IGNORECASE),
    re.compile(r"^Praise\b", re.IGNORECASE),
    re.compile(r"^Learn from experts", re.IGNORECASE),
)


def _is_reference(chapter: str | None, book_title: str) -> bool:
    if not chapter:
        return False
    if chapter.strip().lower() == book_title.strip().lower():
        return True
    return any(p.match(chapter) for p in _REFERENCE_CHAPTER_PATTERNS)


def _clean_header_text(text: str | None) -> str | None:
    if not text:
        return None
    cleaned = _EMPHASIS_RE.sub("", text).strip()
    return cleaned or None


def _resolve_chapter(meta: dict[str, Any]) -> str | None:
    for key in _HEADER_KEYS:
        cleaned = _clean_header_text(meta.get(key))
        if cleaned:
            return cleaned
    return None


@dataclass
class Chunk:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _build_splitters() -> tuple[MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter]:
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=_HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    return header_splitter, recursive_splitter


def chunk_pages(pages: list[dict], book_title: str) -> list[Chunk]:
    """Split cleaned per-page markdown into ~500-token chunks.

    Each page is first split by markdown headers (so chapter/section metadata
    can flow through), then each section is cut into size-bounded pieces.
    Headings only appear on the first page of a chapter, so we forward-fill
    the most recently seen chapter title across subsequent pages.
    """
    header_splitter, recursive_splitter = _build_splitters()
    chunks: list[Chunk] = []
    current_chapter: str | None = None

    for page in pages:
        page_num = page.get("page")
        text = page.get("text", "")
        if not text or not text.strip():
            continue

        header_docs = header_splitter.split_text(text) or []

        if not header_docs:
            pieces = recursive_splitter.split_text(text)
            for piece in pieces:
                if len(piece) < MIN_CHUNK_CHARS:
                    continue
                chunks.append(
                    Chunk(
                        text=piece,
                        metadata={
                            "book_title": book_title,
                            "chapter": current_chapter,
                            "page": page_num,
                            "is_reference": _is_reference(current_chapter, book_title),
                        },
                    )
                )
            continue

        for doc in header_docs:
            resolved = _resolve_chapter(doc.metadata)
            if resolved:
                current_chapter = resolved
            pieces = recursive_splitter.split_text(doc.page_content)
            for piece in pieces:
                if len(piece) < MIN_CHUNK_CHARS:
                    continue
                chunks.append(
                    Chunk(
                        text=piece,
                        metadata={
                            "book_title": book_title,
                            "chapter": current_chapter,
                            "page": page_num,
                            "is_reference": _is_reference(current_chapter, book_title),
                        },
                    )
                )

    return chunks
