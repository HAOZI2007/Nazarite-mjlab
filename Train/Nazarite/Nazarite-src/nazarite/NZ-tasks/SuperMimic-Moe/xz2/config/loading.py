# Copyright (c) 2026-2027 zh
"""
内容：
    读取训练／播放配置快照，并覆盖分层配置字段。
"""

import json
from copy import deepcopy
from pathlib import Path


def _merge_mapping(defaults: dict, values: dict) -> dict:
    result = deepcopy(defaults)
    for name, value in values.items():
        if name in result and isinstance(result[name], dict) and isinstance(value, dict):
            result[name] = _merge_mapping(result[name], value)
        else:
            result[name] = deepcopy(value)
    return result


def apply_settings(target, values: dict, *, replace_mappings: bool = False) -> None:
    """按现有字段结构覆盖；局部字典合并，完整快照替换字典。"""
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
            value = deepcopy(value) if replace_mappings else _merge_mapping(current, value)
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
