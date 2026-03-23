"""
Spotify Web API rate limits (rolling window + 429 + Retry-After header).

https://developer.spotify.com/documentation/web-api/concepts/rate-limits
"""
import functools
import logging
import time
from typing import Any, Callable, TypeVar

from spotipy.exceptions import SpotifyException
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def _is_rate_limit_or_server_error(exc: BaseException) -> bool:
    if isinstance(exc, SpotifyException):
        if exc.http_status == 429:
            return True
        if exc.http_status and exc.http_status >= 500:
            return True
    return False


def _sleep_retry_after(exc: SpotifyException) -> None:
    """Honor Spotify's Retry-After (seconds) before tenacity's next attempt."""
    if exc.http_status != 429 or not exc.headers:
        return
    raw = exc.headers.get("Retry-After") or exc.headers.get("retry-after")
    if raw is None:
        return
    try:
        wait_s = float(raw)
    except (ValueError, TypeError):
        return
    wait_s = max(0.0, min(wait_s, 600.0))
    logger.info("Spotify 429: sleeping Retry-After=%s s before retry", wait_s)
    time.sleep(wait_s)


def spotify_retry(func: F) -> F:
    """Retry on 429 / 5xx: wait Retry-After when present, else exponential backoff (1s .. 60s)."""

    @retry(
        retry=retry_if_exception(_is_rate_limit_or_server_error),
        wait=wait_exponential(multiplier=1, min=1, max=60),
        stop=stop_after_attempt(8),
        reraise=True,
        before_sleep=lambda retry_state: logger.warning(
            "Spotify API retry %s: %s",
            retry_state.attempt_number,
            retry_state.outcome.exception() if retry_state.outcome else "",
        ),
    )
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except SpotifyException as e:
            _sleep_retry_after(e)
            raise

    return wrapper  # type: ignore[return-value]
