# Copyright (c) 2026-2027 zh
"""内容：为 XZ2 Parkour 环境挂接单共享静态网格 D435i 深度相机与轻量化蒸馏步进。"""

from __future__ import annotations

import torch
from torch import Tensor

from ...common.supermimic.interfaces import EnvStep
from ..config.xz2_distill_config import XZ2ProofDistillCfg
from ..mdp.depth_camera import DepthRayCasterCamera
from .transition_adapter import XZ2TransitionAdapter


class XZ2DistillAdapter(XZ2TransitionAdapter):
    """复用 XZ2TransitionAdapter 的物理、地形与课程，追加 20 Hz 深度相机并裁剪冗余 RL 奖励。"""

    def __init__(
        self,
        cfg: XZ2ProofDistillCfg,
        *,
        device: str = "cpu",
        play: bool = False,
        render_mode: str | None = None,
        num_envs: int | None = None,
        video_height: int | None = None,
        video_width: int | None = None,
        no_terminations: bool = False,
    ):
        super().__init__(
            cfg,
            device=device,
            play=play,
            render_mode=render_mode,
            terrain_mode="parkour",
            num_envs=num_envs,
            video_height=video_height,
            video_width=video_width,
            no_terminations=no_terminations,
        )
        # 蒸馏不计算 29 项 RL 奖励与锐边穿透，仅保留线速度／角速度跟踪指标用于监控。
        self._episode_reward_sums = {
            name: torch.zeros(self.num_envs, device=self.device)
            for name in ("track_lin_vel_xy_exp", "track_ang_vel_z_exp")
        }
        self._reward_names = ("track_lin_vel_xy_exp", "track_ang_vel_z_exp")
        self.depth_camera = DepthRayCasterCamera(
            self.raw_env.sim.mj_model,
            self.cfg.depth_camera,
            self.cfg.depth_noise,
            self.cfg.depth_corruption,
            self.num_envs,
            self.device,
            play=play,
        )
        self.depth_camera.noise_pipeline.set_enabled_env_mask(self._non_parkour_mask())
        self.last_camera_updated = False
        self.last_done_ids = torch.empty(0, dtype=torch.long, device=self.device)

    def _non_parkour_mask(self) -> Tensor:
        return self.mask_eligible[self.terrain_curriculum.family_ids]

    def _reset_rows(self, ids: Tensor) -> None:
        super()._reset_rows(ids)
        if self.play:
            self.depth_camera.noise_pipeline.set_enabled_env_mask(
                self._non_parkour_mask()
            )
        self.depth_camera.reset(
            ids,
            self.robot.data.root_link_pos_w,
            self.robot.data.root_link_quat_w,
        )

    def _transition_tensors(
        self,
        before,
        actions,
        physical,
        contact_times,
        raw_truncated,
        play_commands,
        episode_sums,
    ):
        """参考 proof-loco 蒸馏环境：仅计算速度跟踪监控项与终止条件，跳过世界模型与其余奖励。"""
        final = self.task.advance(
            before, actions, physical, contact_times=contact_times
        )
        if play_commands is not None:
            final.command.copy_(play_commands)
        terminated = (
            torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            if self.no_terminations
            else self.task.hard_termination(final)
        )
        truncated = raw_truncated.clone()
        if not self.map.plane and not self.no_terminations:
            truncated |= (
                self.task.world_position(final)[:, :2].abs() > self.terrain_half_size
            ).any(-1)

        velocity = self.task.tracking_velocity(final)
        linear_error = velocity[:, :2] - before.command[:, :2]
        angular_error = velocity[:, 2] - before.command[:, 2]
        lin_sq = linear_error.square().sum(-1)
        ang_sq = angular_error.square()
        r_lin = torch.exp(-lin_sq / self.cfg.reward.tracking_linear_variance)
        r_ang = torch.exp(-ang_sq / self.cfg.reward.tracking_angular_variance)
        dt = self.task.dt
        s_lin = self.task.reward_scales["track_lin_vel_xy_exp"]
        s_ang = self.task.reward_scales["track_ang_vel_z_exp"]
        reward = dt * (s_lin * r_lin + s_ang * r_ang)
        episode_sums[0].add_(dt * s_lin * r_lin)
        episode_sums[1].add_(dt * s_ang * r_ang)
        metrics = {
            "reward/track_lin_vel_xy_exp": r_lin.mean(),
            "reward/track_ang_vel_z_exp": r_ang.mean(),
            "tracking_linear_mse": lin_sq.mean(),
            "tracking_angular_mse": ang_sq.mean(),
            "action_rms": actions.square().mean().sqrt(),
            "base_height": self.task.physical_features(final)[:, 0].mean(),
        }
        return final, reward, terminated, truncated, metrics

    @torch.no_grad()
    def step(self, actions: Tensor) -> EnvStep:
        """先刷新 20 Hz 深度相机，再对结束环境执行重置，保证新回合首帧历史干净一致。"""
        before = self._state
        _, _, _, raw_truncated, _ = self.raw_env.step(actions)
        physical = self.task.read_physical(self.raw_env)
        contact_sensor = self.raw_env.scene["feet_ground_contact"]
        sensor = contact_sensor.data
        contact_times = (
            sensor.current_air_time,
            sensor.current_contact_time,
            sensor.last_air_time,
            contact_sensor.compute_first_contact(self.step_dt).float(),
            sensor.last_contact_time,
        )
        episode_sums = tuple(
            self._episode_reward_sums[name] for name in self._reward_names
        )
        final, reward, terminated, truncated, metrics = self._transition_kernel(
            before,
            actions,
            physical,
            contact_times,
            raw_truncated,
            self._play_commands,
            episode_sums,
        )
        if not self.play:
            self.command_curriculum.control_steps += 1
            self.terrain_curriculum.control_steps = self.raw_env.common_step_counter

        self._state = final.detached_clone()
        self.last_camera_updated = self.depth_camera.update(
            self.step_dt,
            self.robot.data.root_link_pos_w,
            self.robot.data.root_link_quat_w,
        )

        done_ids = (terminated | truncated).nonzero().flatten()
        self.last_done_ids = done_ids
        if done_ids.numel():
            self.terrain_curriculum.update(self.raw_env, done_ids, before.command)
        self.terrain_curriculum.advance(
            before.command, self.robot.data.heading_w, self.step_dt
        )

        episode_metrics = {}
        if done_ids.numel():
            episode_metrics = {
                f"episode_reward/{name}": self._episode_reward_sums[name][
                    done_ids
                ].mean()
                / self.cfg.env.episode_length_s
                for name in self._reward_names
            }
            self._reset_rows(done_ids)

        self.last_metrics = metrics
        self.last_metrics.update(episode_metrics)
        return EnvStep(final, self._state, reward, terminated, truncated)

    def terrain_level_metrics(self) -> dict[str, Tensor]:
        """按调用时的课程状态统计全局与各地形族等级。"""
        return {
            "terrain_level": self.terrain_curriculum.levels.float().mean(),
            **{
                f"terrain_level/{name}": self.terrain_curriculum.levels[rows]
                .float()
                .mean()
                for name, rows in self.terrain_family_rows.items()
            },
        }

    def get_depth_observation(self) -> tuple[Tensor, Tensor]:
        return self.depth_camera.get_observation()
