"""Refresh library data and preprocessor without training."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.config import Settings, get_settings
from app.data import local_store
from app.data.collector import collect_user_data
from app.data.preprocessor import Preprocessor
from app.routes.deps import get_spotify_client
from app.spotify.client import SpotifyDataClient
from app.state import app_state

router = APIRouter(prefix="/data", tags=["data"])


@router.post("/sync")
def sync_data(
    client: SpotifyDataClient = Depends(get_spotify_client),
    settings: Settings = Depends(get_settings),
    refresh: bool = Query(
        True,
        description="If true, pull liked + recent from Spotify and refresh caches. "
        "If false, reload the last saved snapshot from disk (no library API calls).",
    ),
) -> dict:
    if refresh:
        local_store.invalidate_discovery_pool_cache(settings)
        liked, recent = collect_user_data(client, settings, force_refresh=True)
        cached = False
        saved_at = None
    else:
        snap = local_store.load_library_snapshot(settings)
        if snap is not None:
            liked, recent, saved_at = snap
            cached = True
        else:
            liked, recent = collect_user_data(client, settings, force_refresh=True)
            cached = False
            saved_at = None

    app_state.liked_tracks = liked
    app_state.recent_tracks = recent
    pre = Preprocessor()
    sequences, _ = pre.fit(liked, recent)
    app_state.preprocessor = pre
    app_state.sequences = sequences
    app_state.discovery_pool_cache = []

    out: dict = {
        "ok": True,
        "cached": cached,
        "num_liked": len(liked),
        "num_recent": len(recent),
        "num_items": pre.num_items,
    }
    if saved_at is not None:
        out["snapshot_saved_at"] = saved_at.isoformat()
    return out
