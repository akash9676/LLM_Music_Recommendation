"""Build item ID maps, interaction sequences, and metadata feature vectors."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

from app.data.collector import TrackRecord


@dataclass
class PreprocessorState:
    track_id_to_idx: Dict[str, int] = field(default_factory=dict)
    idx_to_track_id: Dict[int, str] = field(default_factory=dict)
    metadata_matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 13), dtype=np.float32))
    genre_vocab: List[str] = field(default_factory=list)


class Preprocessor:
    """Maps Spotify track IDs to consecutive indices and builds metadata vectors."""

    TOP_GENRES = 50
    META_DIM = 13  # 10 PCA genres + pop + duration + year

    def __init__(self) -> None:
        self.state = PreprocessorState()
        self._genre_index: Dict[str, int] = {}
        self._pca: Optional[PCA] = None
        self._multi_hot_shape: int = 0

    def fit(
        self,
        liked: List[TrackRecord],
        recent: List[TrackRecord],
    ) -> Tuple[List[List[int]], np.ndarray]:
        """
        Build vocab, sequences, and metadata rows aligned with item indices [1..N]
        (0 reserved for padding).
        """
        all_tracks: Dict[str, TrackRecord] = {}
        for t in liked:
            all_tracks[t.track_id] = t
        for t in recent:
            if t.track_id not in all_tracks:
                all_tracks[t.track_id] = t

        # Global genre vocabulary from liked (primary)
        genre_counts: Dict[str, int] = {}
        for t in liked:
            for g in t.genres:
                genre_counts[g] = genre_counts.get(g, 0) + 1
        sorted_genres = sorted(genre_counts.keys(), key=lambda g: -genre_counts[g])[: self.TOP_GENRES]
        self.state.genre_vocab = sorted_genres
        genre_index = {g: i for i, g in enumerate(sorted_genres)}
        self._genre_index = genre_index

        # Assign indices 1..N
        track_ids = list(all_tracks.keys())
        self.state.track_id_to_idx = {tid: i + 1 for i, tid in enumerate(track_ids)}
        self.state.idx_to_track_id = {i + 1: tid for i, tid in enumerate(track_ids)}
        n_items = len(track_ids)

        # Metadata matrix [n_items+1, META_DIM] — row 0 is padding (zeros)
        meta = np.zeros((n_items + 1, self.META_DIM), dtype=np.float32)

        multi_hot = np.zeros((n_items, len(sorted_genres)), dtype=np.float32)
        pops: List[float] = []
        durs: List[float] = []
        years: List[float] = []

        for i, tid in enumerate(track_ids):
            tr = all_tracks[tid]
            idx = i + 1
            for g in tr.genres:
                if g in genre_index:
                    multi_hot[i, genre_index[g]] = 1.0
            pops.append(float(tr.popularity))
            durs.append(float(tr.duration_ms))
            years.append(_parse_year(tr.release_date))

        # PCA genre block -> 10 dims
        if multi_hot.shape[1] > 0 and n_items >= 2:
            n_comp = min(10, multi_hot.shape[1], max(1, n_items - 1))
            pca = PCA(n_components=n_comp, random_state=42)
            g_emb = pca.fit_transform(multi_hot)
            self._pca = pca
            self._multi_hot_shape = multi_hot.shape[1]
            if g_emb.shape[1] < 10:
                pad = np.zeros((n_items, 10 - g_emb.shape[1]), dtype=np.float32)
                g_emb = np.hstack([g_emb.astype(np.float32), pad])
            else:
                g_emb = g_emb[:, :10].astype(np.float32)
        else:
            self._pca = None
            self._multi_hot_shape = multi_hot.shape[1]
            g_emb = np.zeros((n_items, 10), dtype=np.float32)

        pop_n = _norm_col(np.array(pops, dtype=np.float32))
        dur_n = _norm_col(np.array(durs, dtype=np.float32))
        year_n = _norm_col(np.array(years, dtype=np.float32))

        for i in range(n_items):
            idx = i + 1
            meta[idx, :10] = g_emb[i]
            meta[idx, 10] = pop_n[i]
            meta[idx, 11] = dur_n[i]
            meta[idx, 12] = year_n[i]

        self.state.metadata_matrix = meta

        # Sequence: chronological recent first, then append liked order for density
        seq: List[int] = []
        seen: set[int] = set()

        recent_sorted = sorted(
            [t for t in recent if t.track_id in self.state.track_id_to_idx],
            key=lambda x: x.played_at or 0,
        )
        for t in recent_sorted:
            ix = self.state.track_id_to_idx[t.track_id]
            if ix not in seen:
                seq.append(ix)
                seen.add(ix)

        for t in liked:
            ix = self.state.track_id_to_idx.get(t.track_id)
            if ix is None or ix in seen:
                continue
            seq.append(ix)
            seen.add(ix)

        if len(seq) < 2:
            # Fallback: use liked order only
            seq = [self.state.track_id_to_idx[t.track_id] for t in liked if t.track_id in self.state.track_id_to_idx]
            seq = list(dict.fromkeys(seq))

        sequences = [seq] if seq else [[1]] if n_items else []
        return sequences, meta

    def get_metadata_row(self, item_idx: int) -> np.ndarray:
        return self.state.metadata_matrix[item_idx].copy()

    def encode_track(self, tr: TrackRecord) -> np.ndarray:
        """Build a 13-dim metadata vector for any track (e.g. discovery), aligned with training."""
        vec = np.zeros(self.META_DIM, dtype=np.float32)
        n_genres = len(self._genre_index)
        if n_genres > 0:
            mh = np.zeros((1, self._multi_hot_shape or n_genres), dtype=np.float32)
            if mh.shape[1] != n_genres:
                mh = np.zeros((1, n_genres), dtype=np.float32)
            for g in tr.genres:
                if g in self._genre_index:
                    mh[0, self._genre_index[g]] = 1.0
            if self._pca is not None and mh.shape[1] == self._pca.n_features_in_:
                g_emb = self._pca.transform(mh).astype(np.float32)
                if g_emb.shape[1] < 10:
                    pad = np.zeros((1, 10 - g_emb.shape[1]), dtype=np.float32)
                    g_emb = np.hstack([g_emb, pad])
                vec[:10] = g_emb[0, :10]
            else:
                vec[:10] = 0.0
        pop_n = float(tr.popularity) / 100.0
        vec[10] = max(0.0, min(1.0, pop_n))
        dur_n = float(tr.duration_ms)
        vec[11] = max(0.0, min(1.0, dur_n / 600_000.0))
        y = _parse_year(tr.release_date)
        vec[12] = max(0.0, min(1.0, (y - 1950.0) / (2025.0 - 1950.0)))
        return vec

    @property
    def num_items(self) -> int:
        return max(0, len(self.state.track_id_to_idx))


def _parse_year(release: Optional[str]) -> float:
    if not release:
        return 2000.0
    try:
        y = int(release[:4])
        return float(y)
    except ValueError:
        return 2000.0


def _norm_col(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    mn, mx = float(x.min()), float(x.max())
    if mx - mn < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mn) / (mx - mn)).astype(np.float32)


def metadata_cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity in [0,1] after L2 normalize (if vecs are non-zero)."""
    a2 = a.reshape(1, -1)
    b2 = b.reshape(1, -1)
    a_n = normalize(a2, norm="l2")
    b_n = normalize(b2, norm="l2")
    sim = float(np.dot(a_n[0], b_n[0]))
    return max(0.0, min(1.0, sim))
