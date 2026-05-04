"""OpenAI embedding helpers for converting text chunks into vectors.

Embeddings are the bridge between natural language and vector search. Each
chunk becomes a list of floats that pgvector can compare by distance when a
future question is embedded and searched against the book.
"""

from __future__ import annotations

import logging
import time

from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from .config import EMBED_MODEL, OPENAI_API_KEY

log = logging.getLogger(__name__)

# Retry only on truly transient errors. Most 4xx responses (BadRequest,
# Authentication, PermissionDenied, NotFound) are bugs in our request, so they
# should fail fast instead of hiding the problem behind retries.
_RETRYABLE_ERRORS: tuple[type[Exception], ...] = (
    RateLimitError,        # 429
    APIConnectionError,    # network-level: DNS, connection reset, etc.
    APITimeoutError,       # request exceeded client timeout
    InternalServerError,   # 5xx
)

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    """Create the OpenAI client lazily so imports do not require credentials."""
    global _client
    if _client is None:
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set")
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


def embed_batch(texts: list[str], max_retries: int = 5) -> list[list[float]]:
    """Embed texts with exponential backoff on transient API failures."""
    client = _get_client()
    delay = 1.0
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
            # OpenAI returns embeddings in the same order as the input list, so
            # callers can zip vectors back to their source chunks safely.
            return [d.embedding for d in resp.data]
        except _RETRYABLE_ERRORS as e:
            if attempt == max_retries:
                raise
            log.warning(
                "embedding attempt %d/%d failed (%s); retrying in %.1fs",
                attempt, max_retries, type(e).__name__, delay,
            )
            time.sleep(delay)
            # Simple exponential backoff gives rate limits and network hiccups
            # room to clear without hammering the API.
            delay *= 2
    raise RuntimeError("unreachable")
