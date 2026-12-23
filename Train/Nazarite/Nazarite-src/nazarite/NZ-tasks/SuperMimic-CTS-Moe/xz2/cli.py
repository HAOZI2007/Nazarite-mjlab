"""Command line entry used by the task-local training script."""

import sys

import tyro

import mjlab

from .config.train_cfg import SuperMimicTrainConfig
from .rl import training


def train_main(task_id: str, arguments: list[str]) -> None:
    if task_id not in training.TASK_MODES:
        raise ValueError(f"Unknown XZ2 SuperMimic task: {task_id}")
    args = tyro.cli(
        SuperMimicTrainConfig,
        args=arguments,
        prog=f"{sys.argv[0]} {task_id}",
        config=mjlab.TYRO_FLAGS,
    )
    training.launch_training(task_id, args)
