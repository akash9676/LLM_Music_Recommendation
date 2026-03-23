"""Per-request session: dedup tracks and current interaction sequence."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Set


class RecMode(str, Enum):
    shuffle = "shuffle"
    smart_shuffle = "smart_shuffle"


@dataclass
class Session:
    used_spotify_ids: Set[str] = field(default_factory=set)
    interaction_indices: List[int] = field(default_factory=list)
    mode: RecMode = RecMode.shuffle

    def mark_played(self, spotify_id: str, item_idx: int | None = None) -> None:
        self.used_spotify_ids.add(spotify_id)
        if item_idx is not None and item_idx > 0:
            self.interaction_indices.append(item_idx)
            # keep last 200 for context
            if len(self.interaction_indices) > 200:
                self.interaction_indices = self.interaction_indices[-200:]

    def already_used(self, spotify_id: str) -> bool:
        return spotify_id in self.used_spotify_ids

    def reset(self) -> None:
        self.used_spotify_ids.clear()
        self.interaction_indices.clear()
