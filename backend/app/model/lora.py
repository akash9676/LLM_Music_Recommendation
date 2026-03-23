"""Low-rank adaptation (LoRA) for SASRec attention Q/K/V projections."""
from __future__ import annotations

import math
import torch
import torch.nn as nn

from app.model.sasrec import SASRec


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with trainable low-rank delta."""

    def __init__(self, linear: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad = False

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank if rank > 0 else 0.0

        in_f = linear.in_features
        out_f = linear.out_features
        self.lora_a = nn.Linear(in_f, rank, bias=False)
        self.lora_b = nn.Linear(rank, out_f, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.linear(x)
        if self.rank == 0:
            return base
        return base + self.scaling * self.lora_b(self.lora_a(x))


def apply_lora_to_sasrec(model: SASRec, rank: int, alpha: float) -> SASRec:
    """Inject LoRA into every attention query/key/value Linear. Freeze all non-LoRA params."""
    for layer in model.layers:
        attn = layer.attn
        attn.query = LoRALinear(attn.query, rank, alpha)  # type: ignore[assignment]
        attn.key = LoRALinear(attn.key, rank, alpha)  # type: ignore[assignment]
        attn.value = LoRALinear(attn.value, rank, alpha)  # type: ignore[assignment]

    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad = True
        else:
            p.requires_grad = False

    return model


def lora_trainable_parameters(model: nn.Module):
    for n, p in model.named_parameters():
        if p.requires_grad:
            yield p


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
