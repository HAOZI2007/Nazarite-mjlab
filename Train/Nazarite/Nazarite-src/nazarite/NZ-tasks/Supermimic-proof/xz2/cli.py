# Copyright (c) 2026-2027 zh
"""
内容：
    把 XZ2 SuperMimic 训练参数解析从统一入口收回本任务，入口只做任务识别。

用法：
    uv run --no-sync python Nazarite-src/scripts/train_xz2_supermimic_proof.py Nazarite-XZ2-SuperMimic-Proof-Flat --device cuda:0 --num-envs 1024
"""

from __future__ import annotations

import sys

import tyro

import mjlab

from .config.train_cfg import DISTILL_TASK_ID, SuperMimicTrainConfig
from .rl import training


def train_main(task_id: str, arguments: list[str]) -> None:
    """按任务标识分发到 SuperMimic 教师训练或 PROOF 深度学生蒸馏。"""
    if task_id == DISTILL_TASK_ID:
        from .rl.distill_training import distill_train_main

        distill_train_main(task_id, arguments)
        return
    args = tyro.cli(
        SuperMimicTrainConfig,
        args=arguments,
        prog=f"{sys.argv[0]} {task_id}",
        config=mjlab.TYRO_FLAGS,
    )
    training.launch_training(task_id, args)
