"""
Persist Spotify-fetched data locally to reduce Web API calls and respect rate limits.

See: https://developer.spotify.com/documentation/web-api/concepts/rate-limits
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from app.config import Settings
from app.data.track_record import TrackRecord

logger = logging.getLogger(__name__)

LIBRARY_FILE = "library_snapshot.json"
ARTIST_GENRES_FILE = "artist_genres.json"
DISCOVERY_POOL_FILE = "discovery_pool.json"


def _cache_dir(settings: Settings) -> Path:
    d = Path(settings.spotify_cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _parse_iso(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def liked_fingerprint(liked_ids: Set[str]) -> str:
    """Short hash so we can invalidate discovery cache when the library changes."""
    raw = ",".join(sorted(liked_ids))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


# --- TrackRecord JSON ---


def track_record_to_dict(t: TrackRecord) -> dict[str, Any]:
    d: dict[str, Any] = {
        "track_id": t.track_id,
        "name": t.name,
        "artist_ids": t.artist_ids,
        "artist_names": t.artist_names,
        "album_id": t.album_id,
        "album_name": t.album_name,
        "popularity": t.popularity,
        "duration_ms": t.duration_ms,
        "release_date": t.release_date,
        "genres": t.genres,
        "played_at": t.played_at.isoformat() if t.played_at else None,
    }
    return d


def track_record_from_dict(d: dict[str, Any]) -> TrackRecord:
    played_at = None
    if d.get("played_at"):
        try:
            played_at = datetime.fromisoformat(str(d["played_at"]).replace("Z", "+00:00"))
        except ValueError:
            played_at = None
    return TrackRecord(
        track_id=d["track_id"],
        name=d.get("name") or "",
        artist_ids=list(d.get("artist_ids") or []),
        artist_names=list(d.get("artist_names") or []),
        album_id=d.get("album_id"),
        album_name=d.get("album_name"),
        popularity=int(d.get("popularity") or 0),
        duration_ms=int(d.get("duration_ms") or 0),
        release_date=d.get("release_date"),
        genres=list(d.get("genres") or []),
        played_at=played_at,
    )


# --- Library snapshot ---


def save_library_snapshot(settings: Settings, liked: List[TrackRecord], recent: List[TrackRecord]) -> None:
    path = _cache_dir(settings) / LIBRARY_FILE
    payload = {
        "version": 1,
        "saved_at": _iso(_utc_now()),
        "liked": [track_record_to_dict(t) for t in liked],
        "recent": [track_record_to_dict(t) for t in recent],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Wrote library snapshot (%d liked, %d recent) to %s", len(liked), len(recent), path)


def load_library_snapshot(settings: Settings) -> Optional[Tuple[List[TrackRecord], List[TrackRecord], datetime]]:
    path = _cache_dir(settings) / LIBRARY_FILE
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        saved_at = _parse_iso(payload["saved_at"])
        liked = [track_record_from_dict(x) for x in payload.get("liked") or []]
        recent = [track_record_from_dict(x) for x in payload.get("recent") or []]
        return liked, recent, saved_at
    except (KeyError, json.JSONDecodeError, ValueError, TypeError) as e:
        logger.warning("Could not load library snapshot: %s", e)
        return None


def library_snapshot_fresh(settings: Settings, saved_at: datetime) -> bool:
    age = (_utc_now() - saved_at.astimezone(timezone.utc)).total_seconds()
    return age < float(settings.library_cache_ttl_seconds)


# --- Artist genres (merge file; grows over time) ---


def load_artist_genre_map(settings: Settings) -> Dict[str, List[str]]:
    path = _cache_dir(settings) / ARTIST_GENRES_FILE
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw = payload.get("genres") or {}
        return {str(k): list(v) if isinstance(v, list) else [] for k, v in raw.items()}
    except (json.JSONDecodeError, TypeError) as e:
        logger.warning("Could not load artist genre cache: %s", e)
        return {}


def save_artist_genre_map(settings: Settings, genres: Dict[str, List[str]]) -> None:
    path = _cache_dir(settings) / ARTIST_GENRES_FILE
    payload = {"version": 1, "updated_at": _iso(_utc_now()), "genres": genres}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def merge_artist_genres_into_cache(
    settings: Settings,
    updates: Dict[str, List[str]],
) -> Dict[str, Any]:
    """Merge API results into on-disk map and persist. Returns full map."""
    current = load_artist_genre_map(settings)
    for aid, gs in updates.items():
        if gs:
            current[aid] = list(gs)
        elif aid not in current:
            current[aid] = []
    save_artist_genre_map(settings, current)
    return current


def genres_for_ids(settings: Settings, artist_ids: List[str]) -> Dict[str, List[str]]:
    """Subset of cached genres for the given ids (no API)."""
    m = load_artist_genre_map(settings)
    return {aid: list(m.get(aid, [])) for aid in artist_ids if aid}


# --- Discovery pool ---


def invalidate_discovery_pool_cache(settings: Settings) -> None:
    path = _cache_dir(settings) / DISCOVERY_POOL_FILE
    path.unlink(missing_ok=True)


def try_load_discovery_pool(
    settings: Settings,
    liked_ids: Set[str],
) -> Optional[List[TrackRecord]]:
    path = _cache_dir(settings) / DISCOVERY_POOL_FILE
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        saved_at = _parse_iso(payload["saved_at"])
        fp = payload.get("liked_fingerprint") or ""
        if fp != liked_fingerprint(liked_ids):
            logger.debug("Discovery pool cache fingerprint mismatch; rebuilding.")
            return None
        age = (_utc_now() - saved_at.astimezone(timezone.utc)).total_seconds()
        if age > float(settings.discovery_pool_cache_ttl_seconds):
            logger.debug("Discovery pool cache expired; rebuilding.")
            return None
        tracks = [track_record_from_dict(x) for x in payload.get("tracks") or []]
        if not tracks:
            return None
        logger.info("Loaded %d discovery candidates from disk cache", len(tracks))
        return tracks
    except (KeyError, json.JSONDecodeError, ValueError, TypeError) as e:
        logger.warning("Could not load discovery pool cache: %s", e)
        return None


def save_discovery_pool(settings: Settings, liked_ids: Set[str], pool: List[TrackRecord]) -> None:
    if not pool:
        return
    path = _cache_dir(settings) / DISCOVERY_POOL_FILE
    payload = {
        "version": 1,
        "saved_at": _iso(_utc_now()),
        "liked_fingerprint": liked_fingerprint(liked_ids),
        "tracks": [track_record_to_dict(t) for t in pool],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved discovery pool (%d tracks) to %s", len(pool), path)
