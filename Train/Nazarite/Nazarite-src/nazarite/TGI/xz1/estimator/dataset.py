"""Loading and validating episode-separated velocity-estimator datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .networks import FRAME_DIM, HISTORY_LENGTH


class EpisodeDataset(Dataset):
    """Concatenate NPZ episodes after validating the estimator data contract."""

    def __init__(self, files: list[str | Path]):
        if not files:
            raise ValueError("At least one episode NPZ file is required")
        xs, ys = [], []
        for path in files:
            with np.load(path, allow_pickle=False) as episode:
                if "x" not in episode or "target_v_base" not in episode:
                    raise ValueError(f"{path} must contain x and target_v_base")
                x = np.asarray(episode["x"], dtype=np.float32)
                y = np.asarray(episode["target_v_base"], dtype=np.float32)
            if x.ndim != 3 or x.shape[1:] != (HISTORY_LENGTH, FRAME_DIM):
                raise ValueError(f"{path}: expected x [N, 4, 57], got {x.shape}")
            if y.shape != (x.shape[0], 3):
                raise ValueError(f"{path}: expected target_v_base [N, 3], got {y.shape}")
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"{path} contains NaN or Inf")
            xs.append(torch.from_numpy(x))
            ys.append(torch.from_numpy(y))
        self.x = torch.cat(xs)
        self.y = torch.cat(ys)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]
