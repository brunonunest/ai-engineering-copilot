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

_COMPILED = [re.compile(p, re.MULTILINE | re.IGNORECASE) for p in COMMON_NOISE_PATTERNS]
_MULTI_BLANK = re.compile(r"\n{3,}")


def clean_markdown(md: str) -> str:
    """Strip O'Reilly header/footer/page-number chrome from a page's markdown."""
    out = md
    for pat in _COMPILED:
        out = pat.sub("", out)
    out = _MULTI_BLANK.sub("\n\n", out)
    return out.strip()
