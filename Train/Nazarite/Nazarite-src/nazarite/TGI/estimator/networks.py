"""Deployable MLP estimator for XZ1 base-frame linear velocity."""

from __future__ import annotations

import torch
from torch import nn

FRAME_DIM = 57
HISTORY_LENGTH = 4
INPUT_DIM = FRAME_DIM * HISTORY_LENGTH
OUTPUT_DIM = 3


class LinVelEstimator(nn.Module):
    """Estimate latest-frame base velocity from four oldest-to-newest frames.

    Inputs may have shape ``[B, 4, 57]`` or ``[B, 228]``. Normalization values
    are buffers and therefore travel with the model checkpoint for deployment.
    """

    def __init__(
        self,
        obs_dim: int = INPUT_DIM,
        hidden_dims: tuple[int, ...] = (256, 128, 64),
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        if obs_dim != INPUT_DIM:
            raise ValueError(f"XZ1 estimator expects {INPUT_DIM} inputs, got {obs_dim}")
        if not hidden_dims or min(hidden_dims) < 1:
            raise ValueError("hidden_dims must contain positive layer sizes")

        layers: list[nn.Module] = []
        width = obs_dim
        for hidden in hidden_dims:
            layers.extend((nn.Linear(width, hidden), nn.ReLU()))
            width = hidden
        layers.append(nn.Linear(width, OUTPUT_DIM))
        self.net = nn.Sequential(*layers)
        self.register_buffer("input_mean", torch.zeros(FRAME_DIM))
        self.register_buffer("input_std", torch.ones(FRAME_DIM))
        self.register_buffer("target_mean", torch.zeros(OUTPUT_DIM))
        self.register_buffer("target_std", torch.ones(OUTPUT_DIM))
        if device is not None:
            self.to(device)

    @torch.no_grad()
    def set_normalization(
        self,
        input_mean: torch.Tensor,
        input_std: torch.Tensor,
        target_mean: torch.Tensor,
        target_std: torch.Tensor,
        min_std: float = 1.0e-4,
    ) -> None:
        """Install statistics computed from the training split only."""
        expected = (
            (input_mean, (FRAME_DIM,), "input_mean"),
            (input_std, (FRAME_DIM,), "input_std"),
            (target_mean, (OUTPUT_DIM,), "target_mean"),
            (target_std, (OUTPUT_DIM,), "target_std"),
        )
        for value, shape, name in expected:
            if tuple(value.shape) != shape or not torch.isfinite(value).all():
                raise ValueError(f"{name} must be finite with shape {shape}")
        if (input_std <= 0).any() or (target_std <= 0).any():
            raise ValueError("normalization standard deviations must be positive")
        self.input_mean.copy_(input_mean.to(self.input_mean))
        self.input_std.copy_(input_std.to(self.input_std).clamp_min(min_std))
        self.target_mean.copy_(target_mean.to(self.target_mean))
        self.target_std.copy_(target_std.to(self.target_std).clamp_min(min_std))

    def normalize_input(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.shape[-2:] == (HISTORY_LENGTH, FRAME_DIM):
            return ((obs - self.input_mean) / self.input_std).flatten(-2)
        if obs.shape[-1] != INPUT_DIM:
            raise ValueError(
                f"Expected [..., {HISTORY_LENGTH}, {FRAME_DIM}] or [..., "
                f"{INPUT_DIM}], got {tuple(obs.shape)}"
            )
        frames = obs.reshape(*obs.shape[:-1], HISTORY_LENGTH, FRAME_DIM)
        return ((frames - self.input_mean) / self.input_std).flatten(-2)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        normalized = self.normalize_input(obs)
        return self.net(normalized) * self.target_std + self.target_mean


# Keep the initial local prototype's spelling available to existing experiments.
lin_vel_estimator = LinVelEstimator
