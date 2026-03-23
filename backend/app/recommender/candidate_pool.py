"""Build discovery candidates via genre search and related artists (no recommendations API)."""
from __future__ import annotations

from typing import Dict, List, Set

from app.config import Settings
from app.data import local_store
from app.data.collector import TrackRecord
from app.spotify.artist_catalog import fetch_genres_for_artists
from app.spotify.client import SpotifyDataClient


def build_discovery_pool(
    client: SpotifyDataClient,
    settings: Settings,
    liked: List[TrackRecord],
    liked_ids: Set[str],
    target_size: int = 400,
    *,
    force_refresh: bool = False,
) -> List[TrackRecord]:
    """Collect candidate tracks not in liked_ids using genre queries and artist top tracks."""
    if not force_refresh:
        cached = local_store.try_load_discovery_pool(settings, liked_ids)
        if cached is not None:
            return cached

    seen: Set[str] = set(liked_ids)
    out: List[TrackRecord] = []
    genre_counts: Dict[str, int] = {}
    for t in liked:
        for g in t.genres:
            genre_counts[g] = genre_counts.get(g, 0) + 1
    top_genres = sorted(genre_counts.keys(), key=lambda x: -genre_counts[x])[:15]

    for g in top_genres:
        if len(out) >= target_size:
            break
        try:
            resp = client.search_tracks(f"genre:{g}", limit=20)
            if not resp.get("tracks", {}).get("items"):
                resp = client.search_tracks(g, limit=20)
        except Exception:
            continue
        for it in resp.get("tracks", {}).get("items") or []:
            if not it or not it.get("id"):
                continue
            tid = it["id"]
            if tid in seen:
                continue
            rec = _track_from_search_item(it)
            if rec:
                seen.add(tid)
                out.append(rec)
            if len(out) >= target_size:
                break

    # No genre tags (e.g. Spotify GET /artists returns 403): genre: queries add nothing.
    # Seed the pool with track search per liked artist so we still have non-library candidates.
    if not top_genres and len(out) < target_size:
        artist_seeds: List[str] = []
        seen_lower: Set[str] = set()
        for t in liked[:60]:
            for nm in (t.artist_names or [])[:1]:
                n = (nm or "").strip()
                if not n:
                    continue
                key = n.lower()
                if key in seen_lower:
                    continue
                seen_lower.add(key)
                artist_seeds.append(n)
                if len(artist_seeds) >= 24:
                    break
            if len(artist_seeds) >= 24:
                break
        for name in artist_seeds:
            if len(out) >= target_size:
                break
            q = name.replace('"', "").strip()
            if not q:
                continue
            try:
                resp = client.search_tracks(f"artist:{q}", limit=25)
            except Exception:
                continue
            for it in resp.get("tracks", {}).get("items") or []:
                if not it or not it.get("id"):
                    continue
                tid = it["id"]
                if tid in seen:
                    continue
                rec = _track_from_search_item(it)
                if rec:
                    seen.add(tid)
                    out.append(rec)
                if len(out) >= target_size:
                    break

    # Artist top tracks from liked artists
    artist_ids: List[str] = []
    for t in liked[:80]:
        artist_ids.extend(t.artist_ids[:2])
    artist_ids = list(dict.fromkeys(artist_ids))[:30]

    for aid in artist_ids:
        if len(out) >= target_size:
            break
        try:
            top = client.get_artist_top_tracks(aid)
        except Exception:
            continue
        for it in top.get("tracks") or []:
            if not it.get("id"):
                continue
            tid = it["id"]
            if tid in seen:
                continue
            rec = _track_from_search_item(it)
            if rec:
                seen.add(tid)
                out.append(rec)
            if len(out) >= target_size:
                break

    _hydrate_genres(settings, client, out)
    local_store.save_discovery_pool(settings, liked_ids, out)
    return out


def _hydrate_genres(settings: Settings, client: SpotifyDataClient, tracks: List[TrackRecord]) -> None:
    ids: List[str] = []
    for t in tracks:
        ids.extend(t.artist_ids[:2])
    ids = list(dict.fromkeys(ids))[:80]
    genres_map = fetch_genres_for_artists(settings, client, ids)
    for t in tracks:
        gset: Set[str] = set()
        for aid in t.artist_ids:
            gset.update(genres_map.get(aid, []))
        t.genres = sorted(gset)


def _track_from_search_item(track: dict) -> TrackRecord | None:
    if not track.get("id"):
        return None
    artists = track.get("artists") or []
    album = track.get("album") or {}
    return TrackRecord(
        track_id=track["id"],
        name=track.get("name") or "",
        artist_ids=[a["id"] for a in artists if a.get("id")],
        artist_names=[a.get("name", "") for a in artists],
        album_id=album.get("id"),
        album_name=album.get("name"),
        popularity=int(track.get("popularity") or 0),
        duration_ms=int(track.get("duration_ms") or 0),
        release_date=album.get("release_date"),
        genres=[],
    )
