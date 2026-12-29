# Copyright (c) 2026-2027 zh
"""内容：原地应用XZ2粗糙地形、平地及播放模式配置。"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .xz2_parkour_config import parkour_config
from .xz2_reference_supermimic_config import XZ2ReferenceCfg


def resolve_xz2_supermimic_cfg(
    xz2_cfg: XZ2ReferenceCfg,
    *,
    play: bool = False,
    terrain_mode: str | None = None,
) -> XZ2ReferenceCfg:
    """原地覆盖任务参数，adapter与纯Tensor任务共享同一配置。"""
    cfg = xz2_cfg
    if terrain_mode == "parkour" and cfg.terrain.mode != "parkour":
        cfg = parkour_config(cfg)
    elif terrain_mode in ("rough", "flat") and cfg.terrain.mode == "parkour":
        # 跨阶段保留机器人控制和网络预算，恢复目标任务的奖励、指令与物理随机化。
        target = XZ2ReferenceCfg()
        target.terrain.field_cache_dir = cfg.terrain.field_cache_dir
        for name in ("terrain", "commands", "reward", "reset", "domain_randomization"):
            setattr(cfg, name, getattr(target, name))
        cfg.teacher.exteroceptive_dropout = target.teacher.exteroceptive_dropout
    if terrain_mode is not None:
        cfg.terrain.mode = terrain_mode
    if play:
        cfg.noise.add_noise = False
        cfg.terrain.curriculum = False
        cfg.teacher.exteroceptive_dropout = 0.0
        if cfg.terrain.mode == "parkour":
            for name in ("x", "y", "yaw"):
                cfg.reset.base_offset["pose_range"][name] = (0.0, 0.0)
    return cfg


def _make_env_cfg(play, xz2_cfg, terrain_mode, terrain_map):
    from ..xz2_supermimic_env_cfg import make_xz2_supermimic_env_cfg

    xz2_cfg = xz2_cfg if xz2_cfg is not None else XZ2ReferenceCfg()
    cfg = resolve_xz2_supermimic_cfg(xz2_cfg, play=play, terrain_mode=terrain_mode)
    env_cfg = make_xz2_supermimic_env_cfg(cfg, terrain_map=terrain_map)
    if play:
        # 播放持续运行，跌倒重置仍由adapter的任务终止判定负责。
        del env_cfg.terminations["time_out"]
    return env_cfg


def nazarite_xz2_rough_env_cfg(
    play: bool = False,
    *,
    xz2_cfg: XZ2ReferenceCfg | None = None,
    terrain_map=None,
) -> ManagerBasedRlEnvCfg:
    """创建保留完整固定连通地图的粗糙地形环境配置。"""
    return _make_env_cfg(play, xz2_cfg, "rough", terrain_map)


def nazarite_xz2_flat_env_cfg(
    play: bool = False,
    *,
    xz2_cfg: XZ2ReferenceCfg | None = None,
    terrain_map=None,
) -> ManagerBasedRlEnvCfg:
    """创建平地配置，沿用同一套任务协议与名义控制参数。"""
    return _make_env_cfg(play, xz2_cfg, "flat", terrain_map)


def nazarite_xz2_parkour_env_cfg(
    play: bool = False,
    *,
    xz2_cfg: XZ2ReferenceCfg | None = None,
    terrain_map=None,
) -> ManagerBasedRlEnvCfg:
    """创建资产布局驱动的二阶段 Parkour 环境配置。"""
    return _make_env_cfg(play, xz2_cfg, "parkour", terrain_map)
