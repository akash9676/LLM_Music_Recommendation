"""PyTorch Dataset for SASRec (next-item prediction)."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class SASRecDataset(Dataset):
    """
    Each sample: padded input sequence, positions, target item id, optional negatives for BPR.
    """

    def __init__(
        self,
        sequences: List[List[int]],
        max_len: int,
        num_items: int,
        num_negatives: int = 1,
        mode: str = "train",
    ) -> None:
        self.max_len = max_len
        self.num_items = num_items
        self.num_negatives = num_negatives
        self.mode = mode
        self.samples: List[Tuple[List[int], int]] = []
        for seq in sequences:
            if len(seq) < 2:
                continue
            for i in range(1, len(seq)):
                hist = seq[:i]
                target = seq[i]
                self.samples.append((hist, target))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        hist, target = self.samples[idx]
        hist = hist[-self.max_len :]
        len_hist = len(hist)
        padded = np.zeros(self.max_len, dtype=np.int64)
        pos = np.zeros(self.max_len, dtype=np.int64)
        padded[-len_hist:] = hist
        pos[-len_hist:] = np.arange(1, len_hist + 1)

        out: dict[str, torch.Tensor] = {
            "items": torch.from_numpy(padded),
            "positions": torch.from_numpy(pos),
            "target": torch.tensor(target, dtype=torch.long),
        }

        if self.mode == "train" and self.num_negatives > 0:
            negs = []
            for _ in range(self.num_negatives):
                n = np.random.randint(1, self.num_items + 1)
                while n == target:
                    n = np.random.randint(1, self.num_items + 1)
                negs.append(n)
            out["negatives"] = torch.tensor(negs, dtype=torch.long)

        return out
