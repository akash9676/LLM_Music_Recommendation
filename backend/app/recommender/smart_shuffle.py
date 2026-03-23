"""Smart shuffle: 2 from liked (SASRec) + 1 discovery (hybrid similarity, with fallbacks)."""
from __future__ import annotations

import random
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from app.data.collector import TrackRecord
from app.data.preprocessor import Preprocessor, metadata_cosine_similarity
from app.model.inference import predict_next, softmax_confidence_over_candidates
from app.model.sasrec import SASRec
from app.config import Settings
from app.recommender.candidate_pool import build_discovery_pool
from app.recommender.session import Session
from app.spotify.client import SpotifyDataClient


def smart_shuffle_batch(
    model: SASRec,
    preprocessor: Preprocessor,
    liked: List[TrackRecord],
    client: SpotifyDataClient,
    settings: Settings,
    session: Session,
    max_seq_len: int,
    device: torch.device,
    similarity_threshold: float = 0.70,
    discovery_pool: List[TrackRecord] | None = None,
) -> Tuple[List[Dict[str, Any]], List[TrackRecord]]:
    """
    Returns (recommendations of length 3, updated_or_same_discovery_pool).
    """
    liked_ids = {t.track_id for t in liked}
    liked_indices = [
        preprocessor.state.track_id_to_idx[t.track_id]
        for t in liked
        if t.track_id in preprocessor.state.track_id_to_idx
    ]
    liked_indices = list(dict.fromkeys(liked_indices))

    seq = list(session.interaction_indices) or liked_indices[:10]

    pool = discovery_pool
    if pool is None:
        pool = build_discovery_pool(client, settings, liked, liked_ids, target_size=400)

    # Liked centroid (metadata + embedding)
    liked_meta = np.stack(
        [preprocessor.get_metadata_row(i) for i in liked_indices],
        axis=0,
    ) if liked_indices else np.zeros((1, 13), dtype=np.float32)
    meta_centroid = liked_meta.mean(axis=0)

    with torch.no_grad():
        if liked_indices:
            idx_t = torch.tensor(liked_indices, device=device, dtype=torch.long)
            emb = model.item_embedding(idx_t)
            emb = F.normalize(emb, p=2, dim=-1)
            emb_centroid = emb.mean(dim=0, keepdim=True)
            emb_centroid = F.normalize(emb_centroid, p=2, dim=-1).squeeze(0)
        else:
            emb_centroid = torch.zeros(model.hidden_size, device=device)

    # 2 liked: SASRec rank among liked candidates (exclude used)
    liked_cands = [
        i
        for i in liked_indices
        if not session.already_used(preprocessor.state.idx_to_track_id[i])
    ]
    if len(liked_cands) < 2:
        liked_cands = [i for i in liked_indices]

    liked_picks: List[Tuple[int, float]] = []
    if liked_cands and seq:
        ranked = predict_next(model, seq, liked_cands, max_seq_len, device, top_k=min(50, len(liked_cands)))
        for item_idx, score in ranked:
            sid = preprocessor.state.idx_to_track_id[item_idx]
            if session.already_used(sid):
                continue
            liked_picks.append((item_idx, score))
            if len(liked_picks) >= 2:
                break

    while len(liked_picks) < 2 and liked_cands:
        for i in liked_cands:
            sid = preprocessor.state.idx_to_track_id[i]
            if session.already_used(sid):
                continue
            if any(i == p[0] for p in liked_picks):
                continue
            liked_picks.append((i, 0.5))
            if len(liked_picks) >= 2:
                break
        if len(liked_picks) < 2:
            break

    # Discovery: hybrid similarity + confidence from proxy SASRec score distribution
    discovery_track: TrackRecord | None = None
    discovery_conf = 0.0

    candidates_meta: List[Tuple[TrackRecord, np.ndarray]] = []
    for tr in pool:
        if tr.track_id in liked_ids or session.already_used(tr.track_id):
            continue
        mv = preprocessor.encode_track(tr)
        candidates_meta.append((tr, mv))

    # Strict match (hybrid >= threshold) plus best-overall fallback. Without fallback,
    # discovery often fails when artist genres are empty (Spotify 403): metadata vecs
    # don't align, hybrid stays < 0.70, and the third slot was filled with liked songs.
    best_strict: Tuple[float, TrackRecord, float, float] | None = None
    best_any: Tuple[float, TrackRecord, float, float] | None = None
    for tr, mv in candidates_meta:
        meta_sim = metadata_cosine_similarity(mv, meta_centroid)
        # Proxy embedding: average of top-3 liked embs by metadata sim
        if liked_indices:
            sims = [
                metadata_cosine_similarity(mv, preprocessor.get_metadata_row(i)) for i in liked_indices
            ]
            order = np.argsort(-np.array(sims))[:3]
            top_idx = [liked_indices[int(j)] for j in order]
            idx_t = torch.tensor(top_idx, device=device, dtype=torch.long)
            e = F.normalize(model.item_embedding(idx_t), p=2, dim=-1).mean(dim=0)
            e = F.normalize(e, p=2, dim=0)
            emb_sim = float(F.cosine_similarity(e.unsqueeze(0), emb_centroid.unsqueeze(0)).item())
            emb_sim = max(0.0, min(1.0, (emb_sim + 1) / 2))
        else:
            emb_sim = meta_sim
        hybrid = 0.6 * emb_sim + 0.4 * meta_sim
        if best_any is None or hybrid > best_any[0]:
            best_any = (hybrid, tr, emb_sim, meta_sim)
        if hybrid >= similarity_threshold:
            if best_strict is None or hybrid > best_strict[0]:
                best_strict = (hybrid, tr, emb_sim, meta_sim)

    chosen = best_strict if best_strict is not None else best_any
    if chosen:
        _, tr, _, _ = chosen
        discovery_track = tr
        if liked_cands and seq:
            confs = softmax_confidence_over_candidates(
                model, seq, liked_cands[: min(100, len(liked_cands))], max_seq_len, device
            )
            discovery_conf = float(np.mean([c for _, c in confs[:5]]) if confs else 0.5)
        else:
            discovery_conf = float(chosen[0])

    # Pool has candidates but similarity failed to rank (shouldn't happen); or pool
    # tracks skipped earlier — pick any unused non-liked track from the pool.
    if discovery_track is None and pool:
        loose = [
            tr
            for tr in pool
            if tr.track_id not in liked_ids and not session.already_used(tr.track_id)
        ]
        if loose:
            discovery_track = random.choice(loose[: min(80, len(loose))])
            discovery_conf = 0.35

    out: List[Dict[str, Any]] = []
    track_by_idx = {preprocessor.state.track_id_to_idx[t.track_id]: t for t in liked}

    for item_idx, score in liked_picks[:2]:
        t = track_by_idx.get(item_idx)
        if not t:
            sid = preprocessor.state.idx_to_track_id.get(item_idx, "")
            t = next((x for x in liked if x.track_id == sid), None)
        if not t:
            continue
        prob = 1 / (1 + np.exp(-score))
        out.append(
            {
                "spotify_id": t.track_id,
                "name": t.name,
                "artist": ", ".join(t.artist_names),
                "confidence": float(min(1.0, max(0.0, prob))),
                "is_discovery": False,
                "item_idx": item_idx,
            }
        )

    if discovery_track:
        out.append(
            {
                "spotify_id": discovery_track.track_id,
                "name": discovery_track.name,
                "artist": ", ".join(discovery_track.artist_names),
                "confidence": float(min(1.0, max(0.0, discovery_conf))),
                "is_discovery": True,
                "item_idx": None,
            }
        )

    # If still short, fill with shuffle liked
    while len(out) < 3:
        filler = next(
            (t for t in liked if not session.already_used(t.track_id) and t.track_id not in {x["spotify_id"] for x in out}),
            None,
        )
        if not filler:
            break
        out.append(
            {
                "spotify_id": filler.track_id,
                "name": filler.name,
                "artist": ", ".join(filler.artist_names),
                "confidence": 0.4,
                "is_discovery": False,
                "item_idx": preprocessor.state.track_id_to_idx.get(filler.track_id),
            }
        )

    return out[:3], pool
