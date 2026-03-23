"""SASRec inference: next-item scores and item embeddings."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from app.model.sasrec import SASRec


def sequence_to_batch(
    sequence: List[int],
    max_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad sequence to [1, max_len]."""
    seq = sequence[-max_len:]
    padded = np.zeros(max_len, dtype=np.int64)
    pos = np.zeros(max_len, dtype=np.int64)
    l = len(seq)
    padded[-l:] = seq
    pos[-l:] = np.arange(1, l + 1)
    items = torch.from_numpy(padded).unsqueeze(0).to(device)
    positions = torch.from_numpy(pos).unsqueeze(0).to(device)
    return items, positions


@torch.no_grad()
def predict_scores_for_candidates(
    model: SASRec,
    sequence: List[int],
    candidate_indices: List[int],
    max_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Returns scores [len(candidates)] for next item (dot product with item emb)."""
    model.eval()
    items, positions = sequence_to_batch(sequence, max_len, device)
    emb = model(items, positions, return_embeddings=True)
    mask = items != 0
    lengths = mask.sum(dim=1).long()
    idx = (lengths - 1).clamp(min=0)
    last = emb[0, idx[0]]
    weight = model.item_embedding.weight
    cands = torch.tensor(candidate_indices, device=device, dtype=torch.long)
    cand_emb = weight[cands]
    scores = torch.matmul(cand_emb, last)
    return scores


@torch.no_grad()
def predict_next(
    model: SASRec,
    sequence: List[int],
    candidate_indices: List[int],
    max_len: int,
    device: torch.device,
    top_k: int = 10,
) -> List[Tuple[int, float]]:
    scores = predict_scores_for_candidates(model, sequence, candidate_indices, max_len, device)
    k = min(top_k, scores.numel())
    vals, idx = torch.topk(scores, k)
    out: List[Tuple[int, float]] = []
    for i in range(k):
        j = int(idx[i].item())
        item_idx = candidate_indices[j]
        out.append((item_idx, float(vals[i].item())))
    return out


@torch.no_grad()
def get_item_embeddings(model: SASRec, item_indices: List[int], device: torch.device) -> np.ndarray:
    """L2-normalized item embedding vectors."""
    model.eval()
    if not item_indices:
        return np.zeros((0, model.hidden_size), dtype=np.float32)
    idx = torch.tensor(item_indices, device=device, dtype=torch.long)
    w = model.item_embedding(idx)
    w = F.normalize(w, p=2, dim=-1)
    return w.cpu().numpy().astype(np.float32)


@torch.no_grad()
def softmax_confidence_over_candidates(
    model: SASRec,
    sequence: List[int],
    candidate_indices: List[int],
    max_len: int,
    device: torch.device,
    temperature: float = 1.0,
) -> List[Tuple[int, float]]:
    scores = predict_scores_for_candidates(model, sequence, candidate_indices, max_len, device)
    probs = F.softmax(scores / temperature, dim=0)
    out: List[Tuple[int, float]] = []
    cands = torch.tensor(candidate_indices, device=device, dtype=torch.long)
    for i in range(scores.numel()):
        out.append((int(cands[i].item()), float(probs[i].item())))
    out.sort(key=lambda x: -x[1])
    return out
