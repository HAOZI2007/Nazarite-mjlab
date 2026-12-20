# Copyright (c) 2026-2027 zh
"""
内容：
    读取SuperMimic播放配置与检查点，只装配策略和归一化统计。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from ..config.xz2_supermimic_config import XZ2SuperMimicCfg

from ..config.loading import apply_settings, read_settings
from .deployment import checkpoint_actor


@dataclass(frozen=True)
class PlaybackSource:
    """训练配置与CPU检查点；播放覆盖施加到独立的配置副本。"""

    cfg: XZ2SuperMimicCfg
    checkpoint: dict


def load_playback_source(checkpoint_file: str | Path) -> PlaybackSource:
    """读取本项目检查点及同目录任务快照，不创建仿真。"""
    path = Path(checkpoint_file).expanduser().resolve()
    settings, _ = read_settings(path.parent / "task_config.json")
    cfg = XZ2SuperMimicCfg()
    apply_settings(cfg, settings, replace_mappings=True)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return PlaybackSource(cfg, checkpoint)


def build_playback_policy(source: PlaybackSource, adapter) -> torch.nn.Module:
    """按检查点网络结构加载策略，允许修改播放环境配置。"""
    policy, _ = checkpoint_actor(source.checkpoint)
    return policy.to(adapter.device)
