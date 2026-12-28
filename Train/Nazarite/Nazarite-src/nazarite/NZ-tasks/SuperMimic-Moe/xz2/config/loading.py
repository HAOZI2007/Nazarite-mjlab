# Copyright (c) 2026-2027 zh
"""
内容：
    读取训练／播放配置快照，并覆盖分层配置字段。
"""

import json
import math
from copy import deepcopy
from pathlib import Path

from .xz2_supermimic_config import XZ2SuperMimicCfg


def _merge_mapping(defaults: dict, values: dict) -> dict:
    result = deepcopy(defaults)
    for name, value in values.items():
        if (
            name in result
            and isinstance(result[name], dict)
            and isinstance(value, dict)
        ):
            result[name] = _merge_mapping(result[name], value)
        else:
            result[name] = deepcopy(value)
    return result


def apply_settings(target, values: dict, *, replace_mappings: bool = False) -> None:
    """按现有字段结构覆盖；局部字典合并，完整快照替换字典。"""
    # 旧完整快照的 PD、延迟和软限位只是占位值，实际由共享资产决定。
    # 局部 JSON 覆盖仍按用户明确指定的参数处理。
    control = values.get("control")
    if (
        replace_mappings
        and "env" in values
        and "runner" in values
        and isinstance(control, dict)
        and "velocity_limit" not in control
    ):
        values = dict(
            values,
            control={
                k: v
                for k, v in control.items()
                if not k.startswith("delay_")
                and k not in ("stiffness", "damping", "soft_joint_pos_limit_factor")
            },
        )
    env = values.get("env")
    if (
        isinstance(env, dict)
        and env.get("num_observations") == 45
        and env.get("num_critic_obs") == 261
    ):
        raise ValueError(
            "Legacy 45-D XZ2 checkpoints use a different observation order and rewards. "
            "Start a new 47-D training run without the old task_config.json."
        )
    for name, value in values.items():
        if name == "stance" and isinstance(value, dict) and "precompensation" in value:
            raise ValueError(
                "Legacy XZ2 stance compensation is incompatible with default-angle "
                "targets. Use a new training run and its task_config.json."
            )
        current = getattr(target, name)
        if callable(current):
            raise AttributeError(f"Configuration field is not writable: {name}")
        if isinstance(current, dict):
            value = (
                deepcopy(value) if replace_mappings else _merge_mapping(current, value)
            )
        elif isinstance(value, dict):
            apply_settings(current, value, replace_mappings=replace_mappings)
            continue
        elif isinstance(current, tuple):
            value = tuple(value)
        setattr(target, name, deepcopy(value))


def read_settings(path: Path) -> tuple[dict, bool]:
    """区分完整快照与局部覆盖，文件和JSON错误直接由原接口抛出。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    wrapped = "config" in payload
    return (payload["config"] if wrapped else payload), wrapped


def load_inference_config(path: Path) -> XZ2SuperMimicCfg:
    """旧检查点播放和导出沿用当时未限速的物理条件。"""
    settings, _ = read_settings(path)
    cfg = XZ2SuperMimicCfg()
    # 旧快照仅在续训时采用新默认值，播放和评估复现当时的命令与评分。
    cfg.flat_walk_enabled = False
    # 旧版按弧度平方计分，未使用时间方差。新快照会覆盖这些兼容值。
    cfg.reward.flat_pitch_scale_deg = math.degrees(1.0)
    cfg.reward.scales.stand_action_variance = 0.0
    cfg.reward.scales.stand_load_variance = 0.0
    cfg.terrain.flat_min_fraction = 0.0
    apply_settings(cfg, settings, replace_mappings=True)
    if "velocity_limit" not in settings.get("control", {}):
        cfg.control.velocity_limit = None
    return cfg
