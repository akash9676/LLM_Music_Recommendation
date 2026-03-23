"""Exponential backoff for Spotify API rate limits."""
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


def spotify_retry(func: F) -> F:
    """Retry on 429 / 5xx with exponential backoff (1s .. 60s)."""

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
            if e.http_status == 429 and e.headers and "Retry-After" in e.headers:
                try:
                    wait_s = float(e.headers["Retry-After"])
                    logger.info("Respecting Retry-After: %s s", wait_s)
                    time.sleep(min(wait_s, 60.0))
                except (ValueError, TypeError):
                    pass
            raise

    return wrapper  # type: ignore[return-value]
