"""Playback control and state."""
from __future__ import annotations

from typing import Any, Callable, Optional, TypeVar

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from spotipy.exceptions import SpotifyException

from app.playback.controller import PlaybackController
from app.routes.deps import get_spotify_client
from app.spotify.client import SpotifyDataClient

router = APIRouter(prefix="/playback", tags=["playback"])

T = TypeVar("T")


def _map_spotify_playback_error(exc: SpotifyException) -> HTTPException:
    """Turn Spotipy errors into HTTP responses (avoid 500 for 'no device')."""
    msg = exc.msg or str(exc)
    if exc.http_status == 404 and (
        "NO_ACTIVE_DEVICE" in msg
        or "No active device" in msg
        or "DEVICE_NOT_FOUND" in msg
    ):
        return HTTPException(
            status_code=409,
            detail=(
                "No active Spotify device. Open Spotify on your phone, desktop, or "
                "https://open.spotify.com , start playback once, then try again."
            ),
        )
    return HTTPException(
        status_code=502,
        detail=f"Spotify playback error ({exc.http_status}): {msg}",
    )


def _run_playback(action: Callable[[], T]) -> T:
    try:
        return action()
    except SpotifyException as e:
        raise _map_spotify_playback_error(e) from e


class PlayBody(BaseModel):
    spotify_id: Optional[str] = None


@router.get("/state")
def playback_state(client: SpotifyDataClient = Depends(get_spotify_client)) -> dict[str, Any]:
    ctrl = PlaybackController(client)
    st = ctrl.get_state()
    if not st:
        return {"is_playing": False, "item": None, "device": None}
    item = st.get("item")
    return {
        "is_playing": st.get("is_playing", False),
        "progress_ms": st.get("progress_ms"),
        "item": _simplify_item(item) if item else None,
        "device": st.get("device", {}).get("name") if st.get("device") else None,
    }


def _simplify_item(item: dict) -> dict[str, Any]:
    artists = item.get("artists") or []
    return {
        "id": item.get("id"),
        "name": item.get("name"),
        "artist": ", ".join(a.get("name", "") for a in artists),
        "image": (item.get("album") or {}).get("images", [{}])[0].get("url"),
        "uri": item.get("uri"),
        "duration_ms": item.get("duration_ms"),
    }


@router.post("/play")
def play(body: PlayBody, client: SpotifyDataClient = Depends(get_spotify_client)) -> dict[str, str]:
    ctrl = PlaybackController(client)

    def _go() -> None:
        if body.spotify_id:
            ctrl.play(track_uri=f"spotify:track:{body.spotify_id}")
        else:
            ctrl.play()

    _run_playback(_go)
    return {"ok": "true"}


@router.post("/pause")
def pause(client: SpotifyDataClient = Depends(get_spotify_client)) -> dict[str, str]:
    _run_playback(lambda: PlaybackController(client).pause())
    return {"ok": "true"}


@router.post("/next")
def next_track(client: SpotifyDataClient = Depends(get_spotify_client)) -> dict[str, str]:
    _run_playback(lambda: PlaybackController(client).next_track())
    return {"ok": "true"}


@router.post("/previous")
def previous_track(client: SpotifyDataClient = Depends(get_spotify_client)) -> dict[str, str]:
    _run_playback(lambda: PlaybackController(client).previous_track())
    return {"ok": "true"}
