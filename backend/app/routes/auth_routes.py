"""OAuth login, callback, refresh."""
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse

from app.config import Settings, get_settings
from app.spotify.auth import (
    build_oauth_manager,
    exchange_code_for_token,
    get_authorization_url,
    refresh_token_if_needed,
)

router = APIRouter(prefix="/auth", tags=["auth"])


def settings_dep() -> Settings:
    return get_settings()


@router.get("/login")
def login(request: Request, settings: Settings = Depends(settings_dep)) -> RedirectResponse:
    if not settings.spotify_client_id or not settings.spotify_client_secret:
        raise HTTPException(
            status_code=500,
            detail="Spotify client ID/secret not configured. Set SPOTIFY_CLIENT_* in .env",
        )
    url = get_authorization_url(settings)
    return RedirectResponse(url=url)


@router.get("/callback")
def callback(
    request: Request,
    code: str | None = None,
    error: str | None = None,
    settings: Settings = Depends(settings_dep),
) -> RedirectResponse:
    if error:
        raise HTTPException(status_code=400, detail=f"Spotify OAuth error: {error}")
    if not code:
        raise HTTPException(status_code=400, detail="Missing authorization code")

    token_info = exchange_code_for_token(settings, code)
    request.session["token_info"] = _serialize_token(token_info)

    # Redirect to frontend (StaticFiles html=True serves index.html at /)
    return RedirectResponse(url="/", status_code=302)


@router.get("/status")
def auth_status(request: Request) -> dict[str, Any]:
    token = request.session.get("token_info")
    return {"authenticated": bool(token and token.get("access_token"))}


@router.post("/refresh")
def refresh(request: Request, settings: Settings = Depends(settings_dep)) -> dict[str, Any]:
    raw = request.session.get("token_info")
    if not raw:
        raise HTTPException(status_code=401, detail="Not authenticated")

    token_info = _deserialize_token(raw)
    updated = refresh_token_if_needed(settings, token_info)
    request.session["token_info"] = _serialize_token(updated)
    return {"ok": True}


@router.post("/logout")
def logout(request: Request) -> dict[str, str]:
    request.session.clear()
    return {"ok": "true"}


def _serialize_token(info: dict) -> dict:
    return {
        "access_token": info.get("access_token"),
        "refresh_token": info.get("refresh_token"),
        "expires_at": info.get("expires_at"),
        "token_type": info.get("token_type", "Bearer"),
        "scope": info.get("scope"),
    }


def _deserialize_token(d: dict) -> dict:
    return dict(d)


def get_token_from_session(request: Request) -> dict:
    raw = request.session.get("token_info")
    if not raw or not raw.get("access_token"):
        raise HTTPException(status_code=401, detail="Not authenticated. Visit /auth/login")
    return _deserialize_token(raw)
