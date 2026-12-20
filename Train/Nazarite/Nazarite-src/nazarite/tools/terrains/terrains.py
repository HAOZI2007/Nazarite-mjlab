"""Terrain-related helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def is_terrain_type(
    env: ManagerBasedRlEnv,
    terrain_name: str,
) -> torch.Tensor:
    """Return a per-environment mask for the requested terrain type."""
    terrain = getattr(env.scene, "terrain", None)
    if terrain is None:
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    cfg = getattr(terrain, "cfg", None)
    if getattr(cfg, "terrain_type", None) == "plane":
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    generator = getattr(cfg, "terrain_generator", None)
    terrain_types = getattr(terrain, "terrain_types", None)
    if generator is None or not isinstance(terrain_types, torch.Tensor):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    names = list(generator.sub_terrains)
    if terrain_name not in names:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    return terrain_types == names.index(terrain_name)