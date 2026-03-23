"""NDCG@k, Hit Rate@k, diversity on embedding space."""
from __future__ import annotations

import math
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

from app.model.sasrec import SASRec


def ndcg_at_k(relevance: List[float], k: int) -> float:
    """relevance: graded relevance of ranked list (higher is better)."""
    rel = relevance[:k]
    if not rel:
        return 0.0
    dcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rel))
    ideal = sorted(rel, reverse=True)
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else 0.0


def hit_rate_at_k(ranked_items: List[int], target: int, k: int) -> float:
    return 1.0 if target in ranked_items[:k] else 0.0


def compute_diversity(item_indices: List[int], model: SASRec, device: torch.device) -> float:
    """Average pairwise cosine distance (1 - cosine sim) on item embeddings."""
    if len(item_indices) < 2:
        return 0.0
    idx = torch.tensor(item_indices, device=device, dtype=torch.long)
    emb = model.item_embedding(idx)
    emb = F.normalize(emb, p=2, dim=-1)
    sim = torch.matmul(emb, emb.T)
    n = emb.size(0)
    total = 0.0
    cnt = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += 1.0 - float(sim[i, j].item())
            cnt += 1
    return float(total / cnt) if cnt else 0.0


def evaluate_sequence_batch(
    model: SASRec,
    sequences: List[List[int]],
    max_len: int,
    device: torch.device,
    k: int = 10,
) -> dict:
    """
    For each sequence, predict next from second-to-last prefix; compare to actual last item.
    Assumes each sequence has length >= 2.
    """
    model.eval()
    ndcgs: List[float] = []
    hits: List[float] = []
    diversities: List[float] = []

    from app.model.inference import predict_next

    with torch.no_grad():
        for seq in sequences:
            if len(seq) < 2:
                continue
            ctx = seq[:-1]
            target = seq[-1]
            # all items except padding as candidates
            num_items = model.num_items
            cands = list(range(1, num_items + 1))

            ranked = predict_next(model, ctx, cands, max_len, device, top_k=k)
            ranked_ids = [r[0] for r in ranked]

            hits.append(hit_rate_at_k(ranked_ids, target, k))

            rel = [1.0 if r[0] == target else 0.0 for r in ranked]
            ndcgs.append(ndcg_at_k(rel, k))

            diversities.append(compute_diversity(ranked_ids[: min(10, len(ranked_ids))], model, device))

    return {
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        f"hit_rate@{k}": float(np.mean(hits)) if hits else 0.0,
        "diversity": float(np.mean(diversities)) if diversities else 0.0,
    }
