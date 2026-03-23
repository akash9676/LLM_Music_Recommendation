"""Shuffle mode: random sample from liked songs."""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from app.data.collector import TrackRecord
from app.recommender.session import Session


def shuffle_recommend(
    liked: List[TrackRecord],
    session: Session,
    count: int = 10,
    track_id_to_idx: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    pool = [t for t in liked if not session.already_used(t.track_id)]
    if not pool:
        pool = list(liked)
    k = min(count, len(pool))
    chosen = random.sample(pool, k=k) if len(pool) >= k else pool
    out: List[Dict[str, Any]] = []
    for t in chosen:
        idx = track_id_to_idx.get(t.track_id) if track_id_to_idx else None
        out.append(
            {
                "spotify_id": t.track_id,
                "name": t.name,
                "artist": ", ".join(t.artist_names) if t.artist_names else "",
                "confidence": 1.0,
                "is_discovery": False,
                "item_idx": idx,
            }
        )
    return out
