"""Shuffle and Smart Shuffle recommendations."""
from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, Query, Request

from app.config import Settings, get_settings
from app.recommender.session import RecMode, Session
from app.recommender.shuffle import shuffle_recommend
from app.recommender.smart_shuffle import smart_shuffle_batch
from app.routes.deps import get_spotify_client
from app.spotify.client import SpotifyDataClient
from app.state import app_state

router = APIRouter(prefix="/recommend", tags=["recommend"])


def _load_rec_session(request: Request) -> Session:
    raw = request.session.get("rec_session") or {}
    s = Session()
    s.used_spotify_ids = set(raw.get("used", []))
    s.interaction_indices = list(raw.get("interaction", []))
    mode = raw.get("mode", "shuffle")
    s.mode = RecMode.smart_shuffle if mode == "smart_shuffle" else RecMode.shuffle
    return s


def _save_rec_session(request: Request, s: Session) -> None:
    request.session["rec_session"] = {
        "used": list(s.used_spotify_ids),
        "interaction": s.interaction_indices[-200:],
        "mode": s.mode.value,
    }


@router.post("/session/mode")
def set_mode(request: Request, mode: str = Query(..., description="shuffle or smart_shuffle")) -> dict[str, str]:
    s = _load_rec_session(request)
    s.mode = RecMode.smart_shuffle if mode == "smart_shuffle" else RecMode.shuffle
    _save_rec_session(request, s)
    return {"mode": s.mode.value}


@router.post("/session/reset")
def reset_session(request: Request) -> dict[str, str]:
    s = Session()
    _save_rec_session(request, s)
    return {"ok": "true"}


@router.get("/shuffle")
def recommend_shuffle(
    request: Request,
    count: int = 10,
    client: SpotifyDataClient = Depends(get_spotify_client),
) -> dict[str, Any]:
    liked = app_state.liked_tracks
    if not liked:
        return {"mode": "shuffle", "tracks": [], "detail": "Run /model/train or /data/sync first"}
    s = _load_rec_session(request)
    s.mode = RecMode.shuffle
    tid_map = app_state.preprocessor.state.track_id_to_idx if app_state.preprocessor else None
    tracks = shuffle_recommend(liked, s, count=count, track_id_to_idx=tid_map)
    for t in tracks:
        s.mark_played(t["spotify_id"], t.get("item_idx"))
    _save_rec_session(request, s)
    return {"mode": "shuffle", "tracks": tracks}


@router.get("/smart-shuffle")
def recommend_smart(
    request: Request,
    count: int = 9,
    client: SpotifyDataClient = Depends(get_spotify_client),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    liked = app_state.liked_tracks
    model = app_state.model
    pre = app_state.preprocessor
    if not liked or model is None or pre is None:
        return {
            "mode": "smart_shuffle",
            "tracks": [],
            "detail": "Train model via POST /model/train first",
        }
    s = _load_rec_session(request)
    s.mode = RecMode.smart_shuffle
    out: List[Dict[str, Any]] = []
    pool: List = list(app_state.discovery_pool_cache)
    batches = max(1, (count + 2) // 3)
    for _ in range(batches):
        batch, pool = smart_shuffle_batch(
            model,
            pre,
            liked,
            client,
            settings,
            s,
            settings.max_seq_length,
            app_state.device,
            similarity_threshold=settings.similarity_threshold,
            discovery_pool=pool if pool else None,
        )
        for t in batch:
            out.append(t)
            s.mark_played(t["spotify_id"], t.get("item_idx"))
        if len(out) >= count:
            break
    app_state.discovery_pool_cache = pool
    _save_rec_session(request, s)
    return {"mode": "smart_shuffle", "tracks": out[:count]}
