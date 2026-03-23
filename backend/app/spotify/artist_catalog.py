"""Fetch artist genres; tolerates 403 and avoids hammering Spotify when the app cannot use GET /artists."""
from __future__ import annotations

import logging
from typing import Dict, List

import spotipy
from spotipy.exceptions import SpotifyException

from app.config import Settings
from app.spotify.auth import spotify_catalog_client
from app.spotify.client import SpotifyDataClient

logger = logging.getLogger(__name__)


def _artists_raw(sp: spotipy.Spotify, artist_ids: List[str]) -> dict:
    """Direct spotipy call (no tenacity retries) to avoid amplifying 429s during bulk genre fetch."""
    if not artist_ids:
        return {"artists": []}
    return sp.artists(artist_ids)


def fetch_genres_for_artists(
    settings: Settings,
    user_client: SpotifyDataClient,
    artist_ids: List[str],
) -> Dict[str, List[str]]:
    """
    Map artist_id -> genres.

    Tries Client Credentials first, then the user's token. Uses raw spotipy (no @spotify_retry)
    so a runaway 429 loop is less likely when many chunks fail.

    If the first batch gets 403 from both catalog and user (or only user when no app token),
    stops immediately with one warning — avoids hundreds of identical errors and rate limits.
    """
    if not artist_ids:
        return {}

    if settings.skip_artist_genre_fetch:
        logger.info(
            "skip_artist_genre_fetch is enabled; skipping GET /artists for %d artist id(s).",
            len({a for a in artist_ids if a}),
        )
        return {}

    unique = list(dict.fromkeys(aid for aid in artist_ids if aid))
    batch = max(1, min(50, settings.spotify_artist_id_batch_size))
    out: Dict[str, List[str]] = {}

    def merge(resp: dict) -> None:
        for a in resp.get("artists") or []:
            if a and a.get("id"):
                out[a["id"]] = list(a.get("genres") or [])

    catalog_sp = spotify_catalog_client(settings)

    for i in range(0, len(unique), batch):
        chunk = unique[i : i + batch]
        got_chunk = False
        cat_403 = False
        usr_403 = False

        if catalog_sp is not None:
            try:
                merge(_artists_raw(catalog_sp, chunk))
                got_chunk = True
            except SpotifyException as e:
                if e.http_status == 403:
                    cat_403 = True
                else:
                    logger.debug("Spotify catalog GET /artists: %s", e)
            except Exception as e:
                logger.debug("Spotify catalog GET /artists error: %s", e)

        if not got_chunk:
            try:
                merge(_artists_raw(user_client.raw, chunk))
                got_chunk = True
            except SpotifyException as e:
                if e.http_status == 403:
                    usr_403 = True
                else:
                    logger.debug("Spotify user-token GET /artists: %s", e)
            except Exception as e:
                logger.debug("Spotify user-token GET /artists error: %s", e)

        if got_chunk:
            continue

        blocked = (cat_403 and usr_403) or (catalog_sp is None and usr_403)
        if blocked:
            if i == 0:
                logger.warning(
                    "Spotify returned 403 on GET /artists for this app (tried client credentials "
                    "and user token). Skipping all remaining artist genre lookups (%d artists). "
                    "Set skip_artist_genre_fetch=true (env SKIP_ARTIST_GENRE_FETCH=1) to skip these "
                    "calls entirely. Sync/training continues without genres (popularity, duration, "
                    "year still used).",
                    len(unique),
                )
                return {}
            logger.debug("GET /artists 403 on a later chunk; stopping genre fetch early.")
            break

    if not out and unique:
        logger.warning(
            "No artist genres could be fetched (%d artists). "
            "Sync continues using popularity/duration/year only.",
            len(unique),
        )

    return out
