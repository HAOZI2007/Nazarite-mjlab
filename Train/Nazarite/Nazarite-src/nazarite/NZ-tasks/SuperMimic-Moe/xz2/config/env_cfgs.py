"""Factories for flat and rough XZ2 SuperMimic environments."""

from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg

from ..mdp.terrains import TerrainMap
from .xz2_supermimic_config import XZ2SuperMimicCfg


def resolve_xz2_supermimic_cfg(
    cfg: XZ2SuperMimicCfg | None = None, *, play: bool = False,
    terrain_mode: str | None = None,
) -> XZ2SuperMimicCfg:
    """Return a private task config for a training or playback environment."""
    resolved = deepcopy(cfg) if cfg is not None else XZ2SuperMimicCfg()
    if terrain_mode is not None:
        resolved.terrain.mode = terrain_mode
    if not resolved.flat_walk_enabled:
        resolved.terrain.flat_min_fraction = 0.0
    if play:
        resolved.noise.add_noise = False
        resolved.terrain.curriculum = False
    return resolved


def _make_env_cfg(play, cfg, mode, terrain_map=None) -> ManagerBasedRlEnvCfg:
    # Avoid importing the environment while its config package is initializing.
    from ..xz2_supermimic_env_cfg import make_xz2_supermimic_env_cfg

    resolved = resolve_xz2_supermimic_cfg(cfg, play=play, terrain_mode=mode)
    terrain_map = terrain_map or TerrainMap(resolved.terrain)
    env_cfg = make_xz2_supermimic_env_cfg(resolved, terrain_map=terrain_map)
    if play:
        del env_cfg.terminations["time_out"]
        # ``push_robot`` is only registered when domain randomization is
        # enabled.  Playback can also be requested with randomization off, so
        # removing the optional event must be idempotent.
        env_cfg.events.pop("push_robot", None)
    return env_cfg


def xz2_supermimic_flat_env_cfg(
    play: bool = False, *, cfg: XZ2SuperMimicCfg | None = None, terrain_map=None,
) -> ManagerBasedRlEnvCfg:
    return _make_env_cfg(play, cfg, "flat", terrain_map)


def xz2_supermimic_rough_env_cfg(
    play: bool = False, *, cfg: XZ2SuperMimicCfg | None = None, terrain_map=None,
) -> ManagerBasedRlEnvCfg:
    return _make_env_cfg(play, cfg, "rough", terrain_map)
