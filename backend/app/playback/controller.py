"""Spotify playback control."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.spotify.client import SpotifyDataClient


class PlaybackController:
    def __init__(self, client: SpotifyDataClient) -> None:
        self._c = client

    def play(self, track_uri: Optional[str] = None, uris: Optional[List[str]] = None) -> None:
        if uris:
            self._c.play(uris=uris)
        elif track_uri:
            self._c.play(uris=[track_uri])
        else:
            self._c.play()

    def pause(self) -> None:
        self._c.pause()

    def next_track(self) -> None:
        self._c.next_track()

    def previous_track(self) -> None:
        self._c.previous_track()

    def get_state(self) -> Optional[Dict[str, Any]]:
        return self._c.get_playback_state()
