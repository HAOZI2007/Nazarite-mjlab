# Copyright (c) 2026-2027 zh
"""内容：装配 XZ2 SuperMimic 训练器，持久化课程与任务配置快照。"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from ...common.supermimic.config import ExecutionConfig, SuperMimicConfig
from ...common.supermimic.runner import SuperMimicRunner
from ..config.xz2_supermimic_config import XZ2SuperMimicCfg
from .transition_adapter import make_xz2_supermimic_env
from .world_model import XZ2WorldModel

if TYPE_CHECKING:
    from .driver import ActorDriver, MoeCtsDriver


@contextmanager
def _save_timing(timing, name):
    """记录包含失败尝试的保存墙钟，父项与子项不相加。"""
    started = time.perf_counter()
    try:
        yield
    finally:
        timing.record_wall(name, time.perf_counter() - started)


def algorithm_config(cfg):
    """把任务侧驱动配置并入共享算法配置。"""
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


class XZ2SuperMimicRunner(SuperMimicRunner):
    driver: MoeCtsDriver | None
    expert: ActorDriver | None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._driver_metrics = {}
        self._fixed_collection_mask = self.deterministic_collection_mask.clone()

    def _make_world_model(self):
        """XZ2接触头使用固定logit尺度，其余世界模型计算沿用通用实现。"""
        return XZ2WorldModel(self.task, self.config.wm_hidden)

    def _collection_step_metrics(self):
        metrics = {}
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
        if self.driver is not None or self.expert is not None:
            metrics.update(self._driver_metrics)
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
                "flat_env_fraction",
                "flat_command_draws",
                "flat_low_speed_draws",
                "flat_low_speed_fraction",
                "flat_standing_min_load_share",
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

    def _override_actions(self, action, history, observation):
        """按参考实现从环境尾部切出专家与驱动区，其余环境保留当前策略动作。

        驱动区由预训练策略行走，专家区由历史MLP策略行走，两者都只贡献真实数据，
        不参与策略更新；占比随迭代线性衰减到零。
        """
        # 固定组不随命令改变，站立组在每个控制步重新计算。
        self.deterministic_collection_mask = self._fixed_collection_mask
        if self.task.cfg.runner.standing_zero_noise:
            assert self.current is not None
            command = self.current.command
            standing = (
                command[:, :2].norm(dim=-1) + command[:, 2].abs()
                <= self.task.cfg.reward.stand_still_command_threshold
            )
            self.deterministic_collection_mask = self._fixed_collection_mask | standing
        cfg = self.config
        if self.driver is None and self.expert is None:
            return action
        scale = self._driver_scale()
        num_envs = self.env.num_envs
        driver_count = (
            int(scale * cfg.driver_frac * num_envs) if self.driver is not None else 0
        )
        expert_count = (
            int(scale * cfg.expert_frac * num_envs) if self.expert is not None else 0
        )
        index = torch.arange(num_envs, device=self.device)
        driven = index >= num_envs - driver_count
        expert = (index >= num_envs - driver_count - expert_count) & ~driven
        if driven.any() and self.driver is not None:
            # 盲速度任务以HIM命令为目标，外部驱动只接管动作，不改变其余环境的命令。
            action = torch.where(driven[:, None], self.driver.act(observation), action)
        if expert.any() and self.expert is not None:
            action = torch.where(expert[:, None], self.expert.act(observation), action)
        if driven.any() or expert.any():
            self._driver_metrics = {
                "driver/env_count": float(driver_count),
                "driver/expert_env_count": float(expert_count),
            }
        return action

    def _reset_drivers(self, done):
        if self.driver is not None:
            self.driver.reset(done)
        if self.expert is not None:
            self.expert.reset(done)

    def _checkpoint_state(self):
        checkpoint = super()._checkpoint_state()
        checkpoint["xz2_task"] = {
            "curriculum": self.env.curriculum_state_dict(),
            "schedule": {
                "anchor": self.learner.lr_anchor,
                "multiplier": self.learner.lr_multiplier,
                "ramp_start": self.learner.ramp_start,
            },
        }
        return checkpoint

    def save(self, path):
        with (
            _save_timing(self.timing, "save_total"),
            _save_timing(self.timing, "checkpoint_prepare"),
        ):
            super().save(path)

    def _restore_schedule(self, checkpoint):
        """沿用已有曲线或衔接新终点。显式高墙专项新周期仍按指定起点启动。"""
        cfg = self.config
        saved = checkpoint["config"]
        if cfg.lr_decay_start_iteration != saved.get("lr_decay_start_iteration", 0):
            return
        learner = self.learner
        schedule = checkpoint.get("xz2_task", {}).get("schedule", {})
        learner.lr_multiplier = schedule.get("multiplier", 1.0)
        learner.ramp_start = schedule.get("ramp_start", 0)
        # Critic 使用不含 Actor 爬坡因子的基础学习率。旧检查点也保存了此值。
        rate = float(checkpoint["learner"]["critic"]["param_groups"][0]["lr"])
        if cfg.lr_decay_iterations == saved["lr_decay_iterations"]:
            learner.lr_anchor = schedule.get("anchor")
            if not schedule and cfg.learning_rate == saved["learning_rate"]:
                # 旧格式未保存回滚倍率，按已执行的基础学习率反推。
                expected = learner.base_rate(self.iteration)
                if expected > 0:
                    learner.lr_multiplier = rate / expected
            return
        end = cfg.lr_decay_start_iteration + cfg.lr_decay_iterations
        if end <= self.iteration:
            raise ValueError(
                "Changed decay schedule must end after the resume iteration"
            )
        learner.lr_anchor = (self.iteration, rate / learner.lr_multiplier)
        print(
            f"[INFO] Continuing cosine decay from base lr={rate:.8g} "
            f"at iteration {self.iteration} to iteration {end}",
            flush=True,
        )

    def load(self, path, *, continue_run=False, reset_critic=False):
        checkpoint = super().load(
            path, continue_run=continue_run, reset_critic=reset_critic
        )
        if continue_run:
            self._restore_schedule(checkpoint)
            saved = checkpoint.get("xz2_task", {}).get("curriculum")
            if saved is None:
                self.env.resume_progress(self.iteration)
            else:
                self.env.load_curriculum_state_dict(saved)
        return checkpoint


def make_xz2_supermimic_runner(cfg=None, *, device="cpu", log_dir=None, execution=None):
    """构造任务环境、可选驱动策略和任务快照，失败时释放仿真资源。"""
    cfg = cfg if cfg is not None else XZ2SuperMimicCfg()
    config = algorithm_config(cfg)
    if execution is None:
        execution = ExecutionConfig(
            **{
                field.name: getattr(cfg.runner, field.name)
                for field in fields(ExecutionConfig)
            }
        )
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
        if cfg.runner.driver.policy:
            from .driver import MoeCtsDriver

            runner.driver = MoeCtsDriver(
                cfg.runner.driver.policy,
                env.num_envs,
                env.task.default_joint_pos,
                cfg.control.action_scales,
                runner.device,
            )
        if cfg.runner.driver.expert_policy:
            from .driver import ActorDriver

            runner.expert = ActorDriver(
                cfg.runner.driver.expert_policy,
                env.task.spec.observation_dim,
                env.task.spec.action_dim,
                runner.device,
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
