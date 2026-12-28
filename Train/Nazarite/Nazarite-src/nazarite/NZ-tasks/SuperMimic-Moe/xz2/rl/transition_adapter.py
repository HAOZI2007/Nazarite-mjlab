# Copyright (c) 2026-2027 zh
"""
内容：
    从真实XZ2环境提取reset前转移，统一任务记忆、奖励、课程与部分reset时序。
"""

from __future__ import annotations

from types import MethodType

import torch

from mjlab.envs import ManagerBasedRlEnv

from ...common.supermimic.compilation import compile_kernel
from ...common.supermimic.interfaces import EnvStep, TaskState
from ..config.env_cfgs import (
    resolve_xz2_supermimic_cfg,
    xz2_supermimic_flat_env_cfg,
    xz2_supermimic_rough_env_cfg,
)
from ..mdp.curriculums import CommandCurriculum, TerrainCurriculum
from ..mdp.reference_state import ANGULAR_BODY, CONTEXT_COM, FOOT_CONTACT_FORCE
from ..mdp.reference_task import XZ2ReferenceTaskModel
from ..mdp.state_spec import (
    COMMAND_OVERRIDE,
    COMMAND_TIMER,
    CONTEXT_DIM,
    CONTEXT_ENCODER_BIAS,
    CONTEXT_FLAT_TERRAIN,
    CONTEXT_FORWARD_ONLY_TERRAIN,
    CONTEXT_FRICTION,
    CONTEXT_ORIGIN,
    CONTEXT_RANGES,
    CONTEXT_ZERO_PROBABILITY,
    ELAPSED_TIME,
    FORWARD,
)
from ..mdp.terrains import PlaneSurface, TerrainMap, TerrainSurface
from .mjlab_step import step_manual_reset


class XZ2TransitionAdapter:
    """连接原生仿真与CollectionEnv，任务规则由本目录的MDP实现。

    单步顺序为物理推进、复制终态、计算任务奖励／失败、更新真实课程、重置结束行。
    final_state保留重置前状态，next_state提供下一次决策输入。
    """

    # ---------- 初始化 ----------

    def __init__(
        self,
        cfg=None,
        *,
        device="cpu",
        play=False,
        render_mode=None,
        video_height=None,
        video_width=None,
        no_terminations=False,
    ):
        self.cfg = resolve_xz2_supermimic_cfg(cfg, play=play)
        self.play = play
        self.no_terminations = no_terminations
        self.map = TerrainMap(self.cfg.terrain)
        factory = (
            xz2_supermimic_flat_env_cfg
            if self.cfg.terrain.mode == "flat"
            else xz2_supermimic_rough_env_cfg
        )
        env_cfg = factory(play=play, cfg=self.cfg, terrain_map=self.map)
        if no_terminations:
            env_cfg.terminations = {}
        if video_height is not None:
            env_cfg.viewer.height = video_height
        if video_width is not None:
            env_cfg.viewer.width = video_width
        self.raw_env = ManagerBasedRlEnv(
            cfg=env_cfg, device=device, render_mode=render_mode
        )
        if not self.play:
            self.raw_env.step = MethodType(step_manual_reset, self.raw_env)
        try:
            self.device = next(
                iter(self.raw_env.scene.entities.values())
            ).data.joint_pos.device
            self.num_envs = self.raw_env.num_envs
            self.robot = self.raw_env.scene["robot"]
            terrain = self.raw_env.scene.terrain
            if not self.map.plane:
                assert terrain is not None
                self.map.bind(terrain.terrain_origins)
            self.surface = (
                PlaneSurface(device=str(self.device))
                if self.map.plane
                else TerrainSurface.from_model(
                    self.raw_env.sim.mj_model, str(self.device), terrain_map=self.map
                )
            )
            self.task = XZ2ReferenceTaskModel(
                self.cfg,
                self.robot.data.default_joint_pos[0].clone(),
                self.robot.data.soft_joint_pos_limits[0].clone(),
                self.surface,
                device=str(self.device),
            )
            self.task.bind_env(self.raw_env)
            self.foot_geom_id = self.raw_env.sim.mj_model.geom(
                "robot/FL_foot_link_collision"
            ).id
            self.base_body_id = self.task.base_body_id
            self.nominal_body_ipos = torch.as_tensor(
                self.raw_env.sim.mj_model.body_ipos[self.base_body_id].copy(),
                device=self.device,
            )
            self.command_curriculum = CommandCurriculum(
                self.cfg.commands, self.map.family_names, str(self.device)
            )
            self.terrain_curriculum = TerrainCurriculum(
                self.map,
                self.num_envs,
                self.cfg.terrain.max_init_level,
                enabled=self.cfg.terrain.curriculum,
                device=str(self.device),
            )
            if not self.map.plane:
                assert terrain is not None
                # Keep the MjLab scene and the independent per-type progress aligned.
                self.terrain_curriculum.set_initial_families(terrain.terrain_types)
            self.context_version = torch.zeros(
                self.num_envs, dtype=torch.long, device=self.device
            )
            self._state: TaskState | None = None
            self._play_commands = None
            self.last_metrics = {}
            self._episode_reward_sums = {
                name: torch.zeros(self.num_envs, device=self.device)
                for name in self.cfg.to_dict()["reward"]["scales"]
            }
            self._reward_names = tuple(self._episode_reward_sums)
            self._reward_scales = {
                name: getattr(self.cfg.reward.scales, name)
                for name in self._reward_names
            }
            compiled = (
                not self.play
                and self.device.type == "cuda"
                and self.cfg.runner.cuda_graph
            )
            self.task.configure_collection_compile(
                enabled=compiled, backend=self.cfg.algo.compile_backend
            )
            self._transition_kernel = (
                compile_kernel(self._transition_tensors, self.cfg.algo.compile_backend)
                if compiled
                else self._transition_tensors
            )
        except BaseException:
            self.raw_env.close()
            raise

    @property
    def step_dt(self):
        return self.raw_env.step_dt

    def get_state(self):
        """提供当前决策态的独立副本，避免评估修改采集状态。"""
        assert self._state is not None
        return self._state.detached_clone()

    @torch.no_grad()
    def set_play_commands(self, commands=None):
        """播放时固定各环境的速度命令，None恢复原命令采样；不改变训练配置。"""
        if not self.play:
            raise RuntimeError("Command overrides are available only during playback")
        if commands is None:
            self._play_commands = None
            if self._state is not None:
                self._state.memory[:, COMMAND_OVERRIDE] = 0
            return
        values = torch.as_tensor(commands, dtype=torch.float32, device=self.device)
        if values.shape == (3,):
            values = values.unsqueeze(0).expand(self.num_envs, -1)
        if values.shape != (self.num_envs, 3) or not torch.isfinite(values).all():
            raise ValueError("Playback commands must be finite [3] or [num_envs,3]")
        self._play_commands = values.clone()
        if self._state is not None:
            self._state.command.copy_(self._play_commands)
            self._state.memory[:, COMMAND_OVERRIDE] = 1

    # ---------- 回合重置 ----------

    def _set_origins(self, ids):
        if self.cfg.terrain.mode == "flat":
            return
        terrain = self.raw_env.scene.terrain
        assert terrain is not None
        self.terrain_curriculum.sample_wall_levels(ids)
        terrain.env_origins[ids] = self.terrain_curriculum.origins(ids)
        # 同步原生可视化元数据，课程计算仍只有当前adapter这一处。
        terrain.terrain_levels[ids] = (
            self.terrain_curriculum.episode_levels[ids] + self.map.row_offset
        )
        terrain.terrain_types[ids] = (
            self.terrain_curriculum.family_ids[ids] + self.map.rings
        )

    def _context(self, ids):
        context = torch.zeros(
            (ids.numel(), CONTEXT_DIM), dtype=torch.float32, device=self.device
        )
        foot = self.foot_geom_id
        friction = self.raw_env.sim.model.geom_friction
        context[:, CONTEXT_FRICTION] = (
            friction[ids, foot, 0] if friction.ndim == 3 else friction[foot, 0]
        )
        base = self.base_body_id
        ipos = self.raw_env.sim.model.body_ipos
        nominal = self.nominal_body_ipos
        context[:, CONTEXT_COM] = (
            ipos[ids, base] if ipos.ndim == 3 else ipos[base]
        ) - nominal
        context[:, CONTEXT_ENCODER_BIAS] = self.robot.data.encoder_bias[ids]
        context[:, CONTEXT_ORIGIN] = self.raw_env.scene.env_origins[ids]
        bounds, probability = self.command_curriculum.parameters(
            self.terrain_curriculum.family_ids[ids]
        )
        context[:, CONTEXT_RANGES] = bounds
        context[:, CONTEXT_ZERO_PROBABILITY] = probability.squeeze(-1)
        flat_family = (
            self.map.family_names.index("flat")
            if "flat" in self.map.family_names
            else -1
        )
        context[:, CONTEXT_FLAT_TERRAIN] = (
            self.terrain_curriculum.family_ids[ids] == flat_family
        )
        if not self.map.plane:
            directed = getattr(self.raw_env, "_xz2_directed_course", None)
            if directed is None:
                raise RuntimeError("Rough reset did not initialize the course direction")
            context[:, CONTEXT_FORWARD_ONLY_TERRAIN] = directed[ids].float()
        return context

    def _reset_rows(self, ids):
        self._set_origins(ids)
        self.raw_env.reset(env_ids=ids)
        physical = self.task.read_physical(self.raw_env)
        context = self._context(ids)
        reset_state = self.task.initialize_state(physical[ids], context)
        if self._play_commands is not None:
            reset_state.command.copy_(self._play_commands[ids])
            reset_state.memory[:, COMMAND_OVERRIDE] = 1
        if self._state is None:
            self._state = reset_state.detached_clone()
        else:
            self._state.data[ids] = reset_state.data
        self.terrain_curriculum.reset(ids, self.robot.data.root_link_pos_w[ids, :2])
        self.context_version[ids] += 1
        for values in self._episode_reward_sums.values():
            values[ids] = 0

    @torch.no_grad()
    def reset(self, env_ids=None):
        """外部reset不计晋级，保留已加载的课程阶段与逻辑等级。"""
        ids = (
            torch.arange(self.num_envs, device=self.device)
            if env_ids is None
            else env_ids
        )
        if ids.numel() == 0:
            assert self._state is not None
            return self._state.detached_clone()
        self._reset_rows(ids)
        self.last_metrics = {}
        assert self._state is not None
        return self._state.detached_clone()

    # ---------- 真实转移 ----------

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
        """融合转移评分和分项累计，课程步号留在编译边界外。"""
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
        terms = self.task.reward_terms(before, actions, final, terminated.float())
        reward = self.task.dt * sum(
            self._reward_scales[name] * value for name, value in terms.items()
        )
        for name, total in zip(self._reward_names, episode_sums, strict=True):
            total.add_(self.task.dt * self._reward_scales[name] * terms[name])
        velocity = self.task.tracking_velocity(final)
        linear_error = velocity[:, :2] - before.command[:, :2]
        angular_error = velocity[:, 2] - before.command[:, 2]
        metrics = {f"reward/{name}": value.mean() for name, value in terms.items()}
        # 初始命令记在首步，后续命令记在重采样步。固定播放指令不计入采样。
        flat = before.context[:, CONTEXT_FLAT_TERRAIN].bool()
        eligible = flat & ~before.memory[:, COMMAND_OVERRIDE].bool()
        initial = eligible & (before.memory[:, ELAPSED_TIME] == 0)
        resampled = eligible & (before.memory[:, COMMAND_TIMER] <= self.task.dt)
        low, high = self.cfg.commands.low_speed_range

        def slow_forward(state):
            vx = state.command[:, 0]
            return state.memory[:, FORWARD].bool() & (vx >= low) & (vx < high)

        slow = slow_forward(before)
        metrics.update(
            flat_env_fraction=flat.float().mean(),
            flat_command_draws=initial.float().sum() + resampled.float().sum(),
            flat_low_speed_draws=(initial & slow).float().sum()
            + (resampled & slow_forward(final)).float().sum(),
            flat_low_speed_fraction=(eligible & slow).sum()
            / eligible.sum().clamp_min(1),
            tracking_linear_mse=linear_error.square().sum(-1).mean(),
            tracking_angular_mse=angular_error.square().mean(),
            action_rms=actions.square().mean().sqrt(),
            base_height=self.task.physical_features(final)[:, 0].mean(),
            fast_yaw=(final.physical[:, ANGULAR_BODY][:, 2].abs() > 3.0).float().mean(),
        )
        return final, reward, terminated, truncated, metrics

    @torch.no_grad()
    def step(self, actions):
        before = self._state
        assert before is not None
        versions = self.context_version.clone()
        _, _, _, raw_truncated, _ = self.raw_env.step(actions)
        physical = self.task.read_physical(self.raw_env)
        sensor = self.raw_env.scene["feet_ground_contact"].data
        contact_times = (sensor.current_air_time, sensor.current_contact_time)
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
        # reset写入内部副本，外部final和此前next_state保持独立。
        self._state = final.detached_clone()
        early_timeout = self.terrain_curriculum.advance(
            self.raw_env, before.command, self.task.foot_ids
        )
        if early_timeout is not None:
            truncated = truncated | (early_timeout & ~terminated)
        done_ids = (terminated | truncated).nonzero().flatten()
        episode_metrics = {}
        if done_ids.numel():
            # Record actual spawn levels before promotion. Only successful early
            # timeouts need a shorter denominator for the logged reward rates.
            levels = self.terrain_curriculum.episode_levels[done_ids].float()
            self.terrain_curriculum.update(
                self.raw_env, done_ids, before.command, terminated
            )
            duration = self.cfg.env.episode_length_s
            if early_timeout is not None:
                duration = torch.where(
                    early_timeout[done_ids] & ~terminated[done_ids],
                    self.raw_env.episode_length_buf[done_ids].clamp_min(1)
                    * self.step_dt,
                    duration,
                )
            episode_metrics = {
                f"episode_reward/{name}": (
                    self._episode_reward_sums[name][done_ids] / duration
                ).mean()
                for name in self._reward_names
            }
            family_ids = self.terrain_curriculum.family_ids[done_ids]
            survived = (~terminated[done_ids]).to(torch.float32)
            traversed = self.terrain_curriculum.last_success[done_ids].to(torch.float32)
            for family_id, family_name in enumerate(self.map.family_names):
                selected = family_ids == family_id
                if selected.any():
                    episode_metrics[f"terrain_success/{family_name}"] = survived[
                        selected
                    ].mean()
                    episode_metrics[
                        f"terrain_traversal_success/{family_name}"
                    ] = traversed[selected].mean()
                    episode_metrics[f"terrain_level/{family_name}"] = levels[
                        selected
                    ].mean()
            self.terrain_curriculum.resample(done_ids)
            self._reset_rows(done_ids)
        self.last_metrics = metrics
        self.last_metrics.update(episode_metrics)
        standing = (
            before.command[:, :2].norm(dim=-1) + before.command[:, 2].abs()
            <= self.cfg.reward.stand_still_command_threshold
        )
        tracking = self.task.tracking_velocity(final)
        standing_count = standing.sum().clamp_min(1)
        # 使用重置前的终态，避免已结束的行读到下一回合传感器。
        foot_force_z = (
            final.physical[:, FOOT_CONTACT_FORCE].reshape(-1, 4, 3)[..., 2].abs()
        )
        total_load = foot_force_z.sum(dim=-1).clamp_min(1.0e-6)
        left_load = foot_force_z[:, (0, 3)].sum(dim=-1) / total_load
        right_load = foot_force_z[:, (1, 2)].sum(dim=-1) / total_load
        flat_standing = standing & before.context[:, CONTEXT_FLAT_TERRAIN].bool()
        min_share = foot_force_z.amin(-1) / total_load
        self.last_metrics.update(
            flat_standing_min_load_share=(min_share * flat_standing).sum()
            / flat_standing.sum().clamp_min(1),
            standing_fraction=standing.float().mean(),
            standing_vx=(tracking[:, 0].abs() * standing).sum() / standing_count,
            standing_vy=(tracking[:, 1].abs() * standing).sum() / standing_count,
            standing_yaw_rate=(tracking[:, 2].abs() * standing).sum() / standing_count,
            standing_left_load=(left_load * standing).sum() / standing_count,
            standing_right_load=(right_load * standing).sum() / standing_count,
            standing_load_imbalance=((left_load - right_load).abs() * standing).sum()
            / standing_count,
        )
        self.last_metrics.update(
            terrain_level=self.terrain_curriculum.episode_levels.float().mean(),
            command_stage_iteration=float(self.command_curriculum.iteration),
        )
        assert self._state is not None
        return EnvStep(
            final, self._state.detached_clone(), reward, terminated, truncated, versions
        )

    # ---------- 课程持久化与资源释放 ----------

    def curriculum_state_dict(self):
        return {
            "command": self.command_curriculum.state_dict(),
            "terrain": self.terrain_curriculum.state_dict(),
        }

    def load_curriculum_state_dict(self, state):
        self.command_curriculum.load_state_dict(state["command"])
        self.terrain_curriculum.load_state_dict(state["terrain"])
        self.raw_env.common_step_counter = self.command_curriculum.control_steps

    def resume_progress(self, iteration):
        """参考continue_run仅恢复公共进度，不伪装成恢复各环境物理状态。"""
        self.raw_env.common_step_counter = iteration
        self.command_curriculum.control_steps = iteration
        self.terrain_curriculum.control_steps = iteration

    def close(self):
        self.raw_env.close()


def make_xz2_supermimic_env(
    cfg=None,
    *,
    device="cpu",
    play=False,
    render_mode=None,
    video_height=None,
    video_width=None,
    no_terminations=False,
):
    """创建可直接交给SuperMimicRunner的真实XZ2采集环境。"""
    return XZ2TransitionAdapter(
        cfg,
        device=device,
        play=play,
        render_mode=render_mode,
        video_height=video_height,
        video_width=video_width,
        no_terminations=no_terminations,
    )
