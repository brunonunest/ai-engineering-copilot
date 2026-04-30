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

# Retry only on truly transient errors. 4xx (BadRequest, Authentication,
# PermissionDenied, NotFound) are bugs in our request — fail fast instead.
_RETRYABLE_ERRORS: tuple[type[Exception], ...] = (
    RateLimitError,        # 429
    APIConnectionError,    # network-level: DNS, connection reset, etc.
    APITimeoutError,       # request exceeded client timeout
    InternalServerError,   # 5xx
)

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set")
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


def embed_batch(texts: list[str], max_retries: int = 5) -> list[list[float]]:
    """Embed a batch of texts with exponential backoff on transient errors."""
    client = _get_client()
    delay = 1.0
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
            return [d.embedding for d in resp.data]
        except _RETRYABLE_ERRORS as e:
            if attempt == max_retries:
                raise
            log.warning(
                "embedding attempt %d/%d failed (%s); retrying in %.1fs",
                attempt, max_retries, type(e).__name__, delay,
            )
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")
