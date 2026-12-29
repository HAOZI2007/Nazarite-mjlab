# Copyright (c) 2026-2027 zh
"""
内容：
    统一读取训练／播放配置快照并覆盖声明字段。
"""

import json
from dataclasses import fields
from pathlib import Path

from ...common.supermimic.config import SuperMimicConfig


def _merge_mapping(defaults: dict, values: dict, *, replace: bool = False) -> dict:
    result = {} if replace else defaults
    for name, value in values.items():
        if (
            name in defaults
            and isinstance(defaults[name], dict)
            and isinstance(value, dict)
        ):
            value = _merge_mapping(defaults[name], value, replace=replace)
        elif name in defaults and isinstance(defaults[name], tuple):
            value = _tuple_tree(value)
        result[name] = value
    return result


def _tuple_tree(values):
    """恢复 JSON 数组对应的嵌套元组配置结构。"""
    return tuple(
        _tuple_tree(value) if isinstance(value, list) else value for value in values
    )


def apply_settings(target, values: dict, *, replace_mappings: bool = False) -> None:
    """只覆盖已声明配置字段；字典参数允许局部覆盖和自定义键。"""
    for name, value in values.items():
        current = getattr(target, name)
        if isinstance(value, dict):
            if not isinstance(current, dict):
                apply_settings(current, value, replace_mappings=replace_mappings)
                continue
            value = _merge_mapping(current, value, replace=replace_mappings)
        elif isinstance(current, tuple):
            value = _tuple_tree(value)
        setattr(target, name, value)


def load_task_config(path: Path, *, base_cfg=None, default_mode="flat"):
    """读取一次外部JSON并应用配置，返回共享已读取数据的快照。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    settings = payload.get("config", payload)
    cfg = (
        configuration_for_settings(settings, default_mode=default_mode)
        if base_cfg is None
        else base_cfg
    )
    complete = "config" in payload or set(cfg.to_dict()).issubset(settings)
    apply_settings(cfg, settings, replace_mappings=complete)
    return cfg, payload


def configuration_for_settings(settings: dict, *, default_mode="flat"):
    """先选择任务阶段的默认配方，再应用外部配置。"""
    from .xz2_distill_config import XZ2ProofDistillCfg
    from .xz2_reference_supermimic_config import XZ2ReferenceCfg

    if "algorithm" in settings and settings["algorithm"] == "proof_distill_rssm":
        return XZ2ProofDistillCfg()
    mode = settings.get("terrain", {}).get("mode", default_mode)
    return XZ2ReferenceCfg(terrain_mode=mode)


def algorithm_config(cfg):
    """把任务侧驱动配置并入算法预算，并转换为算法配置。"""
    driver = cfg.runner.driver
    values = {
        field.name: getattr(cfg.algo, field.name) for field in fields(SuperMimicConfig)
    }
    values.update(
        driver_frac=driver.frac,
        expert_frac=driver.expert_frac,
        driver_fade=tuple(driver.fade_iterations),
    )
    return SuperMimicConfig(**values)
