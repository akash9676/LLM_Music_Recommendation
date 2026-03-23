"""Train SASRec+LoRA and run offline metrics."""
from __future__ import annotations

from pathlib import Path

import torch
from fastapi import APIRouter, Depends, Query

from app.config import Settings, get_settings
from app.data import local_store
from app.data.collector import collect_user_data
from app.data.preprocessor import Preprocessor
from app.evaluation.metrics import evaluate_sequence_batch
from app.model.lora import apply_lora_to_sasrec
from app.model.sasrec import SASRec
from app.model.trainer import train_sasrec
from app.routes.deps import get_spotify_client
from app.spotify.client import SpotifyDataClient
from app.state import app_state

router = APIRouter(prefix="/model", tags=["model"])


@router.post("/train")
def train_model(
    client: SpotifyDataClient = Depends(get_spotify_client),
    settings: Settings = Depends(get_settings),
    refresh_library: bool = Query(
        False,
        description="If true, refetch liked + recent from Spotify (and invalidate discovery pool cache). "
        "If false, reuse a fresh on-disk snapshot when within library_cache_ttl_seconds.",
    ),
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    app_state.device = device

    if refresh_library:
        local_store.invalidate_discovery_pool_cache(settings)
    liked, recent = collect_user_data(client, settings, force_refresh=refresh_library)
    app_state.liked_tracks = liked
    app_state.recent_tracks = recent

    pre = Preprocessor()
    sequences, _ = pre.fit(liked, recent)
    app_state.preprocessor = pre
    app_state.sequences = sequences

    n = pre.num_items
    if n < 1:
        return {"ok": False, "detail": "No tracks found in library"}

    model = SASRec(
        num_items=n,
        max_seq_len=settings.max_seq_length,
        hidden_size=settings.model_hidden_size,
        num_layers=settings.model_num_layers,
        num_heads=settings.model_num_heads,
        inner_size=settings.model_inner_size,
        hidden_dropout=settings.model_dropout,
        attn_dropout=settings.model_dropout,
    ).to(device)

    model = apply_lora_to_sasrec(model, settings.lora_rank, settings.lora_alpha)

    settings.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result = train_sasrec(
        model,
        sequences,
        val_sequences=None,
        num_items=n,
        max_seq_len=settings.max_seq_length,
        checkpoint_dir=Path(settings.checkpoint_dir),
        device=device,
        epochs=35,
        batch_size=16,
        lr=1e-3,
        patience=5,
        use_lora_only=True,
    )
    app_state.model = model
    app_state.discovery_pool_cache = []

    return {
        "ok": True,
        "num_liked": len(liked),
        "num_recent": len(recent),
        "num_items": n,
        **result,
    }


@router.post("/evaluate")
def evaluate_model(settings: Settings = Depends(get_settings)) -> dict:
    if app_state.model is None or not app_state.sequences:
        return {"detail": "No trained model or sequences", "ndcg@10": 0.0, "hit_rate@10": 0.0, "diversity": 0.0}
    seqs = [s for s in app_state.sequences if len(s) >= 2]
    metrics = evaluate_sequence_batch(
        app_state.model,
        seqs,
        settings.max_seq_length,
        app_state.device,
        k=10,
    )
    return metrics
