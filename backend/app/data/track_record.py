"""Spotify track metadata used across collection, cache, and recommenders."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional


@dataclass
class TrackRecord:
    track_id: str
    name: str
    artist_ids: List[str]
    artist_names: List[str]
    album_id: Optional[str]
    album_name: Optional[str]
    popularity: int
    duration_ms: int
    release_date: Optional[str]
    genres: List[str] = field(default_factory=list)
    played_at: Optional[datetime] = None
