"""Text cleanup for PDF artifacts that would otherwise pollute retrieval.

Embeddings should represent the book's content, not repeated headers, footers,
page numbers, or publisher branding. Removing that repeated chrome improves
both semantic search and keyword search because common noise is no longer
treated as meaningful context.
"""

import re

# O'Reilly PDFs have predictable chrome on every page: chapter-name running
# headers, "| Chapter N: Title" footers, stray page numbers, and a trailing
# O'Reilly brand line. Each pattern below targets one of those artifacts.
COMMON_NOISE_PATTERNS: list[str] = [
    # "| Chapter 3: Evaluation Methodology" style footers
    r"^\s*\|?\s*Chapter\s+\d+\s*[:|].*$",
    # Lines that are only a page number
    r"^\s*\d{1,4}\s*$",
    # O'Reilly brand line variants (straight or curly apostrophe)
    r"^\s*O[\u2019']?Reilly.*$",
    # "Page N of M" artifacts
    r"^\s*Page\s+\d+\s+of\s+\d+\s*$",
    # Bare running header: just a chapter title line used as a header chrome
    r"^\s*Chapter\s+\d+\s*$",
]

# Compile once at import time so each page can be cleaned cheaply during ingest.
_COMPILED = [re.compile(p, re.MULTILINE | re.IGNORECASE) for p in COMMON_NOISE_PATTERNS]
_MULTI_BLANK = re.compile(r"\n{3,}")


def clean_markdown(md: str) -> str:
    """Strip repeated PDF chrome while preserving the page's real prose."""
    out = md
    for pat in _COMPILED:
        out = pat.sub("", out)
    # After deleting whole lines, collapse large gaps so chunking sees normal
    # paragraph spacing instead of artificial whitespace.
    out = _MULTI_BLANK.sub("\n\n", out)
    return out.strip()
