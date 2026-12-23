# Copyright (c) 2026-2027 zh
"""内容：装配 XZ2 SuperMimic 训练器，持久化课程与任务配置快照。"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path

import torch

from ...common.supermimic.config import ExecutionConfig, SuperMimicConfig
from ...common.supermimic.policy import MoeActor
from ...common.supermimic.runner import SuperMimicRunner
from ..config.xz2_supermimic_config import XZ2SuperMimicCfg
from .transition_adapter import make_xz2_supermimic_env
from .world_model import XZ2WorldModel


@contextmanager
def _save_timing(timing, name):
    """记录包含失败尝试的保存墙钟，父项与子项不相加。"""
    started = time.perf_counter()
    try:
        yield
    finally:
        timing.record_wall(name, time.perf_counter() - started)


def algorithm_config(cfg):
    """Validate a standalone algorithm configuration after applying overrides."""
    return SuperMimicConfig(**{
        field.name: getattr(cfg.algo, field.name) for field in fields(SuperMimicConfig)
    })


class XZ2SuperMimicRunner(SuperMimicRunner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fixed_collection_mask = self.deterministic_collection_mask.clone()

    def _make_world_model(self):
        """XZ2接触头使用固定logit尺度，其余世界模型计算沿用通用实现。"""
        return XZ2WorldModel(self.task, self.config.wm_hidden)

    def _collection_step_metrics(self, result):
        metrics = {}
        for role, rows in (("teacher", self.teacher_ids), ("student", self.student_ids)):
            metrics[f"cts/{role}_real_reward"] = result.reward[rows].mean()
            metrics[f"cts/{role}_fall_rate"] = result.terminated[rows].float().mean()
        for name, value in self.env.last_metrics.items():
            if name.startswith("reward/"):
                term = name.removeprefix("reward/")
                weight = getattr(self.env.cfg.reward.scales, term)
                metrics[f"task/reward_raw/{term}"] = value
                metrics[f"task/reward/{term}"] = self.env.step_dt * weight * value
                metrics[f"Reward_Rate/{term}"] = weight * value
            elif name.startswith("episode_reward/"):
                metrics["Episode_Reward/" + name.removeprefix("episode_reward/")] = (
                    value
                )
            elif name.startswith("terrain_success/"):
                family = name.removeprefix("terrain_success/")
                metrics[f"TerrainSuccess/{family}"] = value
            elif name.startswith("terrain_level/"):
                family = name.removeprefix("terrain_level/")
                metrics[f"TerrainLevel/{family}"] = value
            elif name.startswith("terrain_traversal_success/"):
                family = name.removeprefix("terrain_traversal_success/")
                metrics[f"TerrainTraversalSuccess/{family}"] = value
            else:
                metrics[f"task/{name}"] = value
        return metrics

    def _metric_columns(self):
        """一次注册任务全部奖励和设备诊断，回合奖励缺省时保持固定列。"""
        columns = super()._metric_columns()
        scalar = torch.zeros((), device=self.device)
        for name in self.env.cfg.to_dict()["reward"]["scales"]:
            for prefix in (
                "task/reward_raw/",
                "task/reward/",
                "Reward_Rate/",
                "Episode_Reward/",
            ):
                columns[prefix + name] = scalar
        columns.update(
            ("task/" + name, scalar)
            for name in (
                "terrain_level",
                "tracking_linear_mse",
                "tracking_angular_mse",
                "action_rms",
                "base_height",
                "fast_yaw",
                "standing_fraction",
                "standing_vx",
                "standing_vy",
                "standing_yaw_rate",
                "standing_left_load",
                "standing_right_load",
                "standing_load_imbalance",
            )
        )
        for family in self.env.map.family_names:
            columns[f"TerrainSuccess/{family}"] = scalar
            columns[f"TerrainTraversalSuccess/{family}"] = scalar
            columns[f"TerrainLevel/{family}"] = scalar
        return columns

    def _update_collection_noise_mask(self):
        self.deterministic_collection_mask = self._fixed_collection_mask
        if self.task.cfg.runner.standing_zero_noise:
            command = self.current.command
            standing = (
                command[:, :2].norm(dim=-1) + command[:, 2].abs()
                <= self.task.cfg.reward.stand_still_command_threshold
            )
            self.deterministic_collection_mask = self._fixed_collection_mask | standing

    def _checkpoint_state(self):
        checkpoint = super()._checkpoint_state()
        checkpoint["xz2_task"] = {"curriculum": self.env.curriculum_state_dict()}
        return checkpoint

    def save(self, path):
        with (
            _save_timing(self.timing, "save_total"),
            _save_timing(self.timing, "checkpoint_prepare"),
        ):
            super().save(path)

    def init_student(self, path):
        """Load compatible blind weights without loading old configs or optimizers."""
        data = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
        if data.get("format") != "supermimic_moe_velocity_v1":
            raise ValueError("init_student requires a blind SuperMimic-MoE checkpoint")
        layout_fields = ("action_dim", "observation_dim", "history_length")
        if any(data["spec"][key] != getattr(self.spec, key) for key in layout_fields):
            raise ValueError("Blind checkpoint has a different history or action layout")
        student = MoeActor(self.spec, self.config)
        student.load_state_dict(data["actor"], strict=True)
        self.actor.load_state_dict(student.state_dict(), strict=False)

    def load(self, path, *, continue_run=False, reset_critic=False):
        checkpoint = super().load(
            path, continue_run=continue_run, reset_critic=reset_critic
        )
        if continue_run:
            self.env.resume_progress(self.iteration)
        return checkpoint


def make_xz2_supermimic_runner(cfg=None, *, device="cpu", log_dir=None, execution=None):
    """构造任务环境和任务快照，失败时释放仿真资源。"""
    cfg = cfg if cfg is not None else XZ2SuperMimicCfg()
    config = algorithm_config(cfg)
    if execution is None:
        execution = ExecutionConfig(
            **{
                field.name: getattr(cfg.runner, field.name)
                for field in fields(ExecutionConfig)
            }
        )
        if torch.device(device).type == "cpu":
            execution.wm_bf16 = execution.actor_bf16 = execution.critic_bf16 = False
    if execution.cuda_graph:
        raise ValueError("CTS does not yet support CUDA Graph capture")
    if cfg.env.num_envs < 2:
        raise ValueError("CTS requires at least two environments")
    torch.manual_seed(cfg.env.seed)
    env = make_xz2_supermimic_env(cfg, device=device)
    try:
        runner = XZ2SuperMimicRunner(
            env,
            config,
            log_dir=log_dir,
            control_enabled=cfg.runner.enable_control_updates,
            execution=execution,
            collection_groups=env.terrain_curriculum.family_ids,
        )
        if log_dir is not None:
            snapshot = {"config": env.cfg.to_dict()}
            destination = Path(log_dir)
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "task_config.json").write_text(
                json.dumps(snapshot, indent=2) + "\n", encoding="utf-8"
            )
        return runner
    except BaseException:
        env.close()
        raise
