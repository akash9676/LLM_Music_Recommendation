"""Train SASRec with BPR loss; only LoRA parameters are optimized when applied."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from app.data.dataset import SASRecDataset
from app.model.lora import lora_trainable_parameters
from app.model.sasrec import SASRec


def bpr_loss(
    pos_score: torch.Tensor,
    neg_score: torch.Tensor,
) -> torch.Tensor:
    return -torch.log(torch.sigmoid(pos_score - neg_score) + 1e-10).mean()


def train_sasrec(
    model: SASRec,
    train_sequences: List[List[int]],
    val_sequences: Optional[List[List[int]]],
    num_items: int,
    max_seq_len: int,
    checkpoint_dir: Path,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    num_negatives: int = 5,
    patience: int = 5,
    use_lora_only: bool = True,
) -> dict:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    train_ds = SASRecDataset(train_sequences, max_seq_len, num_items, num_negatives=num_negatives)
    if len(train_ds) == 0:
        raise ValueError("No training samples — need sequences with length >= 2")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    params = list(lora_trainable_parameters(model)) if use_lora_only else list(model.parameters())
    if not params:
        params = list(model.parameters())
    opt = AdamW(params, lr=lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_val = float("inf")
    best_path = checkpoint_dir / "sasrec_best.pt"
    stale = 0

    history: dict = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        total = 0.0
        n = 0
        for batch in train_loader:
            items = batch["items"].to(device)
            positions = batch["positions"].to(device)
            target = batch["target"].to(device)
            negs = batch["negatives"].to(device)

            logits = model(items, positions)
            pos_score = logits.gather(1, target.unsqueeze(1)).squeeze(1)
            neg_score = logits.gather(1, negs).mean(dim=1)
            loss = bpr_loss(pos_score, neg_score)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            total += loss.item()
            n += 1

        scheduler.step()
        train_loss = total / max(n, 1)
        history["train_loss"].append(train_loss)

        val_loss = train_loss
        if val_sequences:
            val_loss = _eval_loss(model, val_sequences, num_items, max_seq_len, device, batch_size)

        history["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            stale = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "num_items": num_items,
                    "max_seq_len": max_seq_len,
                },
                best_path,
            )
        else:
            stale += 1
            if stale >= patience:
                break

    if best_path.exists():
        try:
            ckpt = torch.load(best_path, map_location=device, weights_only=False)
        except TypeError:
            ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])

    return {"best_val_loss": best_val, "checkpoint": str(best_path), "history": history}


@torch.no_grad()
def _eval_loss(
    model: SASRec,
    sequences: List[List[int]],
    num_items: int,
    max_len: int,
    device: torch.device,
    batch_size: int,
) -> float:
    model.eval()
    ds = SASRecDataset(sequences, max_len, num_items, num_negatives=1, mode="eval")
    if len(ds) == 0:
        return 0.0
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    total = 0.0
    n = 0
    for batch in loader:
        items = batch["items"].to(device)
        positions = batch["positions"].to(device)
        target = batch["target"].to(device)
        logits = model(items, positions)
        pos_score = logits.gather(1, target.unsqueeze(1)).squeeze(1)
        neg = torch.randint(1, num_items + 1, target.shape, device=device)
        neg_score = logits.gather(1, neg.unsqueeze(1)).squeeze(1)
        loss = bpr_loss(pos_score, neg_score)
        total += loss.item()
        n += 1
    return total / max(n, 1)
