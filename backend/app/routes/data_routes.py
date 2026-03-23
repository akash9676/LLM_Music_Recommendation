"""Refresh library data and preprocessor without training."""
from __future__ import annotations

from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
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
) -> dict:
    liked, recent = collect_user_data(client, settings)
    app_state.liked_tracks = liked
    app_state.recent_tracks = recent
    pre = Preprocessor()
    sequences, _ = pre.fit(liked, recent)
    app_state.preprocessor = pre
    app_state.sequences = sequences
    app_state.discovery_pool_cache = []
    return {
        "ok": True,
        "num_liked": len(liked),
        "num_recent": len(recent),
        "num_items": pre.num_items,
    }
