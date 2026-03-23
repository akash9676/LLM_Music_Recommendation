"""Spotify Web API wrapper with rate-limit aware retries."""
from typing import Any, List, Optional

import spotipy

from app.spotify.rate_limiter import spotify_retry


class SpotifyDataClient:
    """Thin wrapper over spotipy.Spotify for data + search endpoints."""

    def __init__(self, sp: spotipy.Spotify) -> None:
        self._sp = sp

    @spotify_retry
    def get_liked_songs(self, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        return self._sp.current_user_saved_tracks(limit=limit, offset=offset)

    @spotify_retry
    def get_recently_played(self, limit: int = 50) -> dict[str, Any]:
        return self._sp.current_user_recently_played(limit=min(limit, 50))

    @spotify_retry
    def get_artists(self, artist_ids: List[str]) -> dict[str, Any]:
        if not artist_ids:
            return {"artists": []}
        return self._sp.artists(artist_ids)

    @spotify_retry
    def search_tracks(self, query: str, limit: int = 20, offset: int = 0) -> dict[str, Any]:
        return self._sp.search(q=query, type="track", limit=limit, offset=offset)

    @spotify_retry
    def get_artist_top_tracks(self, artist_id: str, market: str = "US") -> dict[str, Any]:
        return self._sp.artist_top_tracks(artist_id, country=market)

    @spotify_retry
    def get_album_tracks(self, album_id: str, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        return self._sp.album_tracks(album_id, limit=limit, offset=offset)

    @spotify_retry
    def get_album(self, album_id: str) -> dict[str, Any]:
        return self._sp.album(album_id)

    @spotify_retry
    def get_tracks(self, track_ids: List[str]) -> dict[str, Any]:
        if not track_ids:
            return {"tracks": []}
        return self._sp.tracks(track_ids)

    # Playback (also retried)
    @spotify_retry
    def get_playback_state(self) -> Optional[dict[str, Any]]:
        return self._sp.current_playback()

    @spotify_retry
    def play(self, uris: Optional[List[str]] = None, context_uri: Optional[str] = None) -> None:
        self._sp.start_playback(uris=uris, context_uri=context_uri)

    @spotify_retry
    def pause(self) -> None:
        self._sp.pause_playback()

    @spotify_retry
    def next_track(self) -> None:
        self._sp.next_track()

    @spotify_retry
    def previous_track(self) -> None:
        self._sp.previous_track()

    @property
    def raw(self) -> spotipy.Spotify:
        return self._sp
