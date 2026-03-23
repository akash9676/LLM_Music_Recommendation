"""Shared FastAPI dependencies."""
from __future__ import annotations

from fastapi import Depends, HTTPException, Request

from app.config import Settings, get_settings
from app.spotify.auth import build_oauth_manager, spotify_from_access_token
from app.spotify.client import SpotifyDataClient


def refresh_session_token(request: Request, settings: Settings) -> dict:
    raw = request.session.get("token_info")
    if not raw or not raw.get("access_token"):
        raise HTTPException(status_code=401, detail="Not authenticated")
    oauth = build_oauth_manager(settings)
    token_info = dict(raw)
    if oauth.is_token_expired(token_info) and token_info.get("refresh_token"):
        refreshed = oauth.refresh_access_token(token_info["refresh_token"])
        token_info = {
            "access_token": refreshed.get("access_token"),
            "refresh_token": refreshed.get("refresh_token", token_info.get("refresh_token")),
            "expires_at": refreshed.get("expires_at"),
            "token_type": refreshed.get("token_type", "Bearer"),
            "scope": refreshed.get("scope"),
        }
        request.session["token_info"] = token_info
    return token_info


def get_spotify_client(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> SpotifyDataClient:
    token_info = refresh_session_token(request, settings)
    sp = spotify_from_access_token(token_info["access_token"])
    return SpotifyDataClient(sp)
