"""Foothold predictor adapted from the reference repository's FPM component."""

from __future__ import annotations

import torch
from torch import nn

from ..constants import NUM_FEET
from ..mdp.interface import SYSTEM_STATE_DIM
from ..world_model.networks import RunningNorm


def foot_predictor_mlp(
    input_size: int, output_size: int, hidden_dims: tuple[int, ...] = (128, 128)
) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = input_size
    for hidden in hidden_dims:
        layers.extend((nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1)))
        width = hidden
    layers.append(nn.Linear(width, output_size))
    return nn.Sequential(*layers)


class FootholdPredictor(nn.Module):
    def __init__(self, in_dim: int = SYSTEM_STATE_DIM, hidden=(128, 128)):
        super().__init__()
        self.in_dim, self.hidden = in_dim, tuple(hidden)
        self.net = foot_predictor_mlp(in_dim, 2 * NUM_FEET, self.hidden)
        self.norm = RunningNorm(in_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Map system state ``[..., D]`` to four base-frame footholds ``[..., 4, 2]``."""
        return self.net(self.norm(state)).view(*state.shape[:-1], NUM_FEET, 2)
