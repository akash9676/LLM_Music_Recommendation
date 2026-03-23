"""Fetch liked songs, recently played, and artist metadata from Spotify."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Set

from app.config import Settings
from app.data import local_store
from app.data.track_record import TrackRecord
from app.spotify.artist_catalog import fetch_genres_for_artists
from app.spotify.client import SpotifyDataClient

__all__ = ["TrackRecord", "collect_user_data"]


def collect_user_data(
    client: SpotifyDataClient,
    settings: Settings,
    *,
    force_refresh: bool = False,
) -> tuple[List[TrackRecord], List[TrackRecord]]:
    """
    Returns (liked_tracks, recently_played_tracks).
    Recently played may overlap with liked; preprocessor merges sequences.

    When ``force_refresh`` is False, returns a cached snapshot if it exists and is
    within ``library_cache_ttl_seconds`` (no Spotify list/history calls).
    """
    if not force_refresh:
        snap = local_store.load_library_snapshot(settings)
        if snap is not None:
            liked, recent, saved_at = snap
            if local_store.library_snapshot_fresh(settings, saved_at) and (liked or recent):
                return liked, recent

    liked: List[TrackRecord] = []
    offset = 0
    page = 50
    max_total = settings.max_liked_songs

    while len(liked) < max_total:
        batch = client.get_liked_songs(limit=min(page, max_total - len(liked)), offset=offset)
        items = batch.get("items") or []
        if not items:
            break
        for it in items:
            rec = _track_from_saved(it)
            if rec:
                liked.append(rec)
        offset += len(items)
        if len(items) < page:
            break

    recent_raw = client.get_recently_played(limit=50)
    recent: List[TrackRecord] = []
    for it in recent_raw.get("items") or []:
        rec = _track_from_play_history(it)
        if rec:
            recent.append(rec)

    # Batch artist genres for all unique artist IDs from liked
    artist_ids: Set[str] = set()
    for t in liked:
        artist_ids.update(t.artist_ids)
    genres_by_artist = fetch_genres_for_artists(settings, client, list(artist_ids))

    for t in liked:
        g: Set[str] = set()
        for aid in t.artist_ids:
            g.update(genres_by_artist.get(aid, []))
        t.genres = sorted(g)

    for t in recent:
        g: Set[str] = set()
        for aid in t.artist_ids:
            g.update(genres_by_artist.get(aid, []))
        t.genres = sorted(g)

    local_store.save_library_snapshot(settings, liked, recent)
    return liked, recent


def _track_from_saved(item: dict[str, Any]) -> Optional[TrackRecord]:
    track = item.get("track")
    if not track or not track.get("id"):
        return None
    return _track_record_from_api(track, played_at=None)


def _track_from_play_history(item: dict[str, Any]) -> Optional[TrackRecord]:
    track = item.get("track")
    if not track or not track.get("id"):
        return None
    played_at = None
    if item.get("played_at"):
        try:
            played_at = datetime.fromisoformat(item["played_at"].replace("Z", "+00:00"))
        except ValueError:
            played_at = None
    return _track_record_from_api(track, played_at=played_at)


def _track_record_from_api(track: dict[str, Any], played_at: Optional[datetime]) -> TrackRecord:
    artists = track.get("artists") or []
    artist_ids = [a["id"] for a in artists if a.get("id")]
    artist_names = [a.get("name", "") for a in artists]
    album = track.get("album") or {}
    release = album.get("release_date")
    return TrackRecord(
        track_id=track["id"],
        name=track.get("name") or "",
        artist_ids=artist_ids,
        artist_names=artist_names,
        album_id=album.get("id"),
        album_name=album.get("name"),
        popularity=int(track.get("popularity") or 0),
        duration_ms=int(track.get("duration_ms") or 0),
        release_date=release,
        played_at=played_at,
    )
