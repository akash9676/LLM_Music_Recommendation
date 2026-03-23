"""Spotify OAuth 2.0 Authorization Code flow."""
from typing import Optional

import spotipy
from spotipy.oauth2 import SpotifyClientCredentials, SpotifyOAuth

from app.config import Settings

SPOTIFY_SCOPES = (
    "user-library-read "
    "user-read-recently-played "
    "user-read-playback-state "
    "user-modify-playback-state "
    "playlist-read-private"
)


def build_oauth_manager(settings: Settings, cache_path: Optional[str] = None) -> SpotifyOAuth:
    return SpotifyOAuth(
        client_id=settings.spotify_client_id,
        client_secret=settings.spotify_client_secret,
        redirect_uri=settings.spotify_redirect_uri,
        scope=SPOTIFY_SCOPES.strip(),
        cache_path=cache_path,
        open_browser=False,
    )


def get_authorization_url(settings: Settings, state: Optional[str] = None) -> str:
    oauth = build_oauth_manager(settings)
    return oauth.get_authorize_url(state=state)


def exchange_code_for_token(settings: Settings, code: str) -> dict:
    oauth = build_oauth_manager(settings)
    token_info = oauth.get_access_token(code, as_dict=True)
    return token_info


def refresh_token_if_needed(settings: Settings, token_info: dict) -> dict:
    oauth = build_oauth_manager(settings)
    if oauth.is_token_expired(token_info):
        refreshed = oauth.refresh_access_token(token_info["refresh_token"])
        return refreshed
    return token_info


def spotify_from_access_token(access_token: str) -> spotipy.Spotify:
    """Build a Spotify API client with a bearer access token."""
    return spotipy.Spotify(auth=access_token)


def spotify_catalog_client(settings: Settings) -> spotipy.Spotify | None:
    """
    App-only token for public catalog endpoints (e.g. GET /artists).
    Use when user OAuth returns 403 on catalog reads (common on restricted/new apps).
    """
    cid, secret = settings.spotify_client_id, settings.spotify_client_secret
    if not cid or not secret:
        return None
    return spotipy.Spotify(
        auth_manager=SpotifyClientCredentials(client_id=cid, client_secret=secret),
    )
