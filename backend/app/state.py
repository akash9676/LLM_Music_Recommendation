"""In-memory application state (single-user dev)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional

import torch

if TYPE_CHECKING:
    from app.data.collector import TrackRecord
    from app.data.preprocessor import Preprocessor
    from app.model.sasrec import SASRec


@dataclass
class AppState:
    preprocessor: Optional["Preprocessor"] = None
    model: Optional["SASRec"] = None
    liked_tracks: List = field(default_factory=list)
    recent_tracks: List = field(default_factory=list)
    sequences: List[List[int]] = field(default_factory=list)
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    discovery_pool_cache: List = field(default_factory=list)


app_state = AppState()
