"""Fetch artist genres with on-disk cache to limit Web API usage (see Spotify rate limits)."""
from __future__ import annotations

import logging
from typing import Dict, List

import spotipy
from spotipy.exceptions import SpotifyException

from app.config import Settings
from app.data import local_store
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

    Uses ``.spotify_cache/artist_genres.json``: only calls GET /artists for IDs not yet cached.
    Persists successful responses so sync/train/smart-shuffle reuse data and stay under
    Spotify's rolling rate limits (https://developer.spotify.com/documentation/web-api/concepts/rate-limits).
    """
    if not artist_ids:
        return {}

    unique = list(dict.fromkeys(aid for aid in artist_ids if aid))
    disk = local_store.load_artist_genre_map(settings)
    # "Known" includes artists we already looked up (even if genres are empty)
    result: Dict[str, List[str]] = {aid: list(disk[aid]) for aid in unique if aid in disk}

    if settings.skip_artist_genre_fetch:
        if unique and not any(result.get(aid) for aid in unique):
            logger.info(
                "skip_artist_genre_fetch: using on-disk genre cache only (%d/%d artists cached).",
                len(result),
                len(unique),
            )
        return {aid: result.get(aid, []) for aid in unique}

    need = [aid for aid in unique if aid not in disk]
    if not need:
        return {aid: result.get(aid, []) for aid in unique}

    batch = max(1, min(50, settings.spotify_artist_id_batch_size))
    api_new: Dict[str, List[str]] = {}

    def merge_resp(resp: dict, dest: Dict[str, List[str]]) -> None:
        for a in resp.get("artists") or []:
            if a and a.get("id"):
                dest[a["id"]] = list(a.get("genres") or [])

    catalog_sp = spotify_catalog_client(settings)

    def persist_partial() -> None:
        if api_new:
            local_store.merge_artist_genres_into_cache(settings, api_new)

    for i in range(0, len(need), batch):
        chunk = need[i : i + batch]
        got_chunk = False
        cat_403 = False
        usr_403 = False

        if catalog_sp is not None:
            try:
                merge_resp(_artists_raw(catalog_sp, chunk), api_new)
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
                merge_resp(_artists_raw(user_client.raw, chunk), api_new)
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
            for aid in chunk:
                if aid not in api_new:
                    api_new[aid] = []
            # First-chunk 403 => app can't use this endpoint; mark all pending IDs as
            # cached empty so we don't retry every sync (rate limit + log spam).
            if i == 0:
                for aid in need:
                    if aid not in api_new:
                        api_new[aid] = []
                logger.warning(
                    "Spotify returned 403 on GET /artists for this app (tried client credentials "
                    "and user token). Cached empty genres for %d artist id(s); using disk cache only "
                    "afterward. Set skip_artist_genre_fetch=true to skip API entirely.",
                    len(need),
                )
            else:
                logger.debug("GET /artists 403 on a later chunk; stopping genre fetch early.")
            persist_partial()
            break

    if api_new:
        local_store.merge_artist_genres_into_cache(settings, api_new)
        disk = local_store.load_artist_genre_map(settings)

    out = {aid: list(disk.get(aid, [])) for aid in unique}
    if not any(out.get(aid) for aid in unique) and unique:
        logger.warning(
            "No artist genres in cache or API (%d artists). "
            "Sync continues using popularity/duration/year only.",
            len(unique),
        )

    return out
