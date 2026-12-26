# Copyright (c) 2026-2027 zh
"""内容：将指定XZ2参考状态、解析速度奖励及真实随机化上下文接入混合专家历史策略训练。"""

import math
from copy import deepcopy

import torch
from torch import Tensor

from ...common.supermimic.compilation import compile_kernel
from ...common.supermimic.interfaces import AlgorithmSpec, TaskState
from .commands import advance_commands, heading_command, sample_commands
from .gait_rewards import gait_phase
from .reference_kinematics import XZ2Kinematics
from .reference_rewards import reference_reward_terms
from .reference_rotations import mat_to_quat, mv3, quat_to_mat
from .reference_state import (
    ANGULAR_BODY,
    AUXILIARY,
    CONTACT_FOUND,
    CONTEXT_COM,
    FEET,
    GENERALIZED_DELTA_DIM,
    GRAVITY,
    HEIGHT,
    JOINT_ACCELERATION,
    JOINT_OFFSET,
    JOINT_VELOCITY,
    MODEL_CONTACT,
    PHYSICAL_DIM,
    POSE,
    ROBOT_STATE,
    SELF_COLLISION_FORCE,
    VELOCITY_HEADING,
    body_planar_velocity,
    body_vertical_velocity,
    tracking_velocity,
    yaw_rotate_inverse,
)
from .state_spec import (
    AIR_TIME,
    COMMAND_OVERRIDE,
    COMMAND_TIMER,
    CONTACT,
    CONTACT_TIME,
    CONTEXT_DIM,
    CONTEXT_DYNAMICS,
    CONTEXT_ENCODER_BIAS,
    ELAPSED_TIME,
    FOOT_NAMES,
    FORWARD,
    HEADING_TARGET,
    JOINT_NAMES,
    MEMORY_DIM,
    PREVIOUS_ACTION,
    PREVIOUS_PREVIOUS_ACTION,
    STANDING,
)
from .structured_dynamics import ResidualDynamics


class XZ2ReferenceTaskModel:
    """独立实现参考XZ2的状态、命令、观测、奖励与回放事件接口。"""

    observation_term_dims = (3, 3, 12, 12, 12, 3)

    def __init__(
        self,
        cfg,
        default_joint_pos: Tensor,
        joint_limits: Tensor,
        surface,
        device="cpu",
    ):
        self.cfg = deepcopy(cfg)
        self.device = torch.device(device)
        self.surface = surface
        self._read_physical_kernel = self._read_physical_tensors
        self.replay_feature_indices = torch.tensor(
            (HEIGHT.start, *range(FEET.start, FEET.stop), VELOCITY_HEADING.stop - 1),
            device=self.device,
            dtype=torch.long,
        )
        self.dt = cfg.sim.timestep * cfg.control.decimation
        self.physical_dim = PHYSICAL_DIM
        self.auxiliary = slice(AUXILIARY.start, self.physical_dim)
        self.root_quat = slice(self.physical_dim, self.physical_dim + 4)
        self.model_input_dim = (
            self.physical_dim + 114 + CONTEXT_DYNAMICS.stop - CONTEXT_DYNAMICS.start
        )
        self.dynamics = ResidualDynamics(self.dt, cfg.control.decimation)
        self.kinematics = XZ2Kinematics(device=str(self.device))
        self.observation_term_dims = type(self).observation_term_dims + (
            (2,) if cfg.experiment.actor_phase else ()
        )
        if (
            sum(self.observation_term_dims) != cfg.env.num_observations
            or cfg.env.num_critic_obs != 262
        ):
            raise ValueError(
                "XZ2 observation dimensions disagree with the gait phase or critic layout"
            )
        self.default_joint_pos = torch.as_tensor(
            default_joint_pos, device=self.device, dtype=torch.float32
        ).clone()
        self.joint_limits = torch.as_tensor(
            joint_limits, device=self.device, dtype=torch.float32
        ).clone()
        self.posture_std = self.default_joint_pos.new_tensor(
            [
                [
                    getattr(cfg.reward.posture, name)[joint.split("_")[1]]
                    for joint in JOINT_NAMES
                ]
                for name in ("std_standing", "std_walking", "std_running")
            ]
        )
        self.gait_offsets = self.default_joint_pos.new_tensor(
            [cfg.reward.gait.offsets[name] for name in FOOT_NAMES]
        )
        # 指定参考提交target/terrain.py的前移11×7网格，顺序为x主序、y次序。
        xs = -0.42 + 0.12 * torch.arange(11, device=self.device)
        ys = -0.36 + 0.12 * torch.arange(7, device=self.device)
        self.scan_points = torch.stack(
            torch.meshgrid(xs, ys, indexing="ij"), -1
        ).reshape(-1, 2)
        noise = cfg.noise.noise_scales
        self.noise_amplitude = (
            self.default_joint_pos.new_tensor(
                (noise.base_ang_vel,) * 3
                + (noise.projected_gravity,) * 3
                + (noise.joint_pos,) * 12
                + (noise.joint_vel,) * 12
                + (0.0,) * (17 if cfg.experiment.actor_phase else 15)
            )
            * cfg.noise.noise_level
        )
        self.spec = AlgorithmSpec(
            self.physical_dim + 4,
            self.physical_dim - 45,
            12,
            sum(self.observation_term_dims),
            cfg.env.num_critic_obs,
            CONTEXT_DIM,
            MEMORY_DIM,
            3,
            "xz2_reference_velocity_v8_residual_fk_startup_dr_v1",
            history_length=cfg.env.num_obs_history,
            model_id="supermimic_moe_velocity_v1",
        )

    # ---------- 真实状态与坐标 ----------

    def surface_height(self, xy: Tensor) -> Tensor:
        """来源高度栅格在域外夹取边缘，不新增任务失败条件。"""
        return self.surface.height_unchecked(xy)

    def bind_env(self, env):
        """在任务设备缓存FL、FR、RL、RR顺序的关节中心与足端site索引。"""
        robot = env.scene["robot"]
        hip_ids, _ = robot.find_bodies(
            tuple(f"{leg}_thigh_link" for leg in FOOT_NAMES), preserve_order=True
        )
        knee_ids, _ = robot.find_bodies(
            tuple(f"{leg}_shank_link" for leg in FOOT_NAMES), preserve_order=True
        )
        foot_ids, _ = robot.find_sites(FOOT_NAMES, preserve_order=True)
        self.hip_ids = torch.as_tensor(hip_ids, dtype=torch.long, device=self.device)
        self.knee_ids = torch.as_tensor(knee_ids, dtype=torch.long, device=self.device)
        self.foot_ids = torch.as_tensor(foot_ids, dtype=torch.long, device=self.device)
        compiled = env.sim.mj_model
        joint_ids = [compiled.joint("robot/" + name).id for name in JOINT_NAMES]
        actuator_for_joint = {
            int(joint): index
            for index, joint in enumerate(compiled.actuator_trnid[:, 0])
        }
        self.actuator_ids = torch.tensor(
            [actuator_for_joint[joint] for joint in joint_ids],
            dtype=torch.long,
            device=self.device,
        )
        self.dof_ids = torch.tensor(
            compiled.jnt_dofadr[joint_ids].copy(), dtype=torch.long, device=self.device
        )
        self.limb_body_ids = torch.tensor(
            [
                compiled.body("robot/" + name.removesuffix("_joint") + "_link").id
                for name in JOINT_NAMES
            ],
            dtype=torch.long,
            device=self.device,
        )
        self.base_body_id = compiled.body("robot/base_link").id
        self.simulation_model = env.sim.model
        ids = self.actuator_ids.cpu().numpy()
        self.nominal_base_mass = torch.tensor(
            compiled.body_mass[self.base_body_id],
            dtype=torch.float32,
            device=self.device,
        )
        self.nominal_limb_mass = torch.tensor(
            compiled.body_mass[self.limb_body_ids.cpu().numpy()].copy(),
            dtype=torch.float32,
            device=self.device,
        )
        self.nominal_kp = torch.tensor(
            compiled.actuator_gainprm[ids, 0].copy(),
            dtype=torch.float32,
            device=self.device,
        )
        self.nominal_kd = torch.tensor(
            -compiled.actuator_biasprm[ids, 2].copy(),
            dtype=torch.float32,
            device=self.device,
        )
        self.nominal_effort_limit = torch.tensor(
            compiled.actuator_forcerange[ids, 1].copy(),
            dtype=torch.float32,
            device=self.device,
        )

    def dynamics_context(self, ids):
        """按真实模型参数生成固定动力学条件；名义值与归一化沿用指定heightmap实现。"""
        mass = self.simulation_model.body_mass
        base_mass = (
            mass[ids, self.base_body_id, None]
            if mass.ndim == 2
            else mass[self.base_body_id].expand(ids.numel(), 1)
        )
        limb_mass = (
            mass[ids][:, self.limb_body_ids]
            if mass.ndim == 2
            else mass[self.limb_body_ids].expand(ids.numel(), -1)
        )
        gain, bias = (
            self.simulation_model.actuator_gainprm,
            self.simulation_model.actuator_biasprm,
        )
        kp = (
            gain[ids][:, self.actuator_ids, 0]
            if gain.ndim == 3
            else gain[self.actuator_ids, 0].expand(ids.numel(), -1)
        )
        kd = (
            -bias[ids][:, self.actuator_ids, 2]
            if bias.ndim == 3
            else -bias[self.actuator_ids, 2].expand(ids.numel(), -1)
        )
        effort_limit = self.simulation_model.actuator_forcerange
        effort_limit = (
            effort_limit[ids][:, self.actuator_ids, 1]
            if effort_limit.ndim == 3
            else effort_limit[self.actuator_ids, 1].expand(ids.numel(), -1)
        )
        return torch.cat(
            (
                (base_mass - self.nominal_base_mass) / 1.5,
                limb_mass / self.nominal_limb_mass - 1.0,
                kp / self.nominal_kp - 1.0,
                kd / self.nominal_kd - 1.0,
                effort_limit / self.nominal_effort_limit - 1.0,
            ),
            -1,
        )

    def configure_collection_compile(self, *, enabled: bool, backend: str):
        """仅编译张量拼接，仿真实体属性读取留在编译边界外。"""
        self._read_physical_kernel = (
            compile_kernel(self._read_physical_tensors, backend)
            if enabled
            else self._read_physical_tensors
        )

    def read_physical(self, env) -> Tensor:
        """读取足端与腿部接触力历史，供参考奖励计算接触事件。"""
        data = env.scene["robot"].data
        sensor = env.scene["feet_ground_contact"].data
        history = env.scene["leg_ground_contact"].data.force_history
        self_collision = env.scene["self_collision"].data.force_history
        momentum = env.scene["robot/root_angmom"].data
        return self._read_physical_kernel(
            data.root_link_pos_w,
            data.heading_w,
            data.body_link_pos_w,
            data.site_pos_w,
            data.projected_gravity_b,
            data.root_link_lin_vel_w,
            data.root_link_ang_vel_b,
            data.joint_pos,
            data.default_joint_pos,
            data.joint_vel,
            data.joint_acc,
            data.site_lin_vel_w,
            sensor.found,
            sensor.force,
            data.actuator_force,
            history,
            self_collision,
            momentum,
            data.root_link_quat_w,
        )

    def _read_physical_tensors(
        self,
        position,
        yaw,
        body_position,
        site_position,
        gravity,
        linear_velocity,
        angular_velocity,
        joint_position,
        default_joint,
        joint_velocity,
        joint_acceleration,
        site_velocity,
        found,
        foot_force,
        actuator_force,
        leg_history,
        self_collision_history,
        angular_momentum,
        quaternion,
    ):
        """静态索引与完整状态拼接在同一编译区执行。"""
        limbs = (
            body_position[:, self.hip_ids],
            body_position[:, self.knee_ids],
            site_position[:, self.foot_ids],
        )
        relative = [
            yaw_rotate_inverse(points - position[:, None], yaw[:, None]).flatten(1)
            for points in limbs
        ]
        height = position[:, 2:3] - self.surface_height(position[:, :2]).unsqueeze(-1)
        leg_force = leg_history.norm(dim=-1).amax(dim=(1, 2)).unsqueeze(-1)
        self_collision_force = self_collision_history.norm(dim=-1).reshape(
            self_collision_history.shape[0], -1
        ).amax(dim=-1, keepdim=True)
        momentum = yaw_rotate_inverse(angular_momentum, yaw)
        return torch.cat(
            (
                height,
                gravity,
                yaw_rotate_inverse(linear_velocity, yaw),
                angular_velocity,
                joint_position - default_joint,
                joint_velocity,
                *relative,
                position[:, :2],
                yaw.unsqueeze(-1),
                joint_acceleration,
                site_velocity[:, self.foot_ids, :2].flatten(1),
                (found > 0).to(position.dtype),
                foot_force.flatten(1),
                actuator_force,
                leg_force,
                momentum,
                self_collision_force,
                quaternion,
            ),
            -1,
        )

    def world_position(self, state: TaskState, ground_z=None) -> Tensor:
        xy = state.physical[:, POSE][:, :2]
        ground = self.surface_height(xy) if ground_z is None else ground_z
        return torch.cat(
            (xy, self.base_height(state).unsqueeze(-1) + ground.unsqueeze(-1)), -1
        )

    def base_height(self, state: TaskState) -> Tensor:
        return state.physical[:, 0]

    def yaw(self, state: TaskState) -> Tensor:
        return state.physical[:, 72]

    def body_linear_velocity(self, state: TaskState) -> Tensor:
        """从同一时刻真实状态恢复机身系xyz线速度，单位为m/s，不引入观测噪声。"""
        return torch.cat(
            (
                body_planar_velocity(state.physical),
                body_vertical_velocity(state.physical).unsqueeze(-1),
            ),
            -1,
        )

    def tracking_velocity(self, state: TaskState) -> Tensor:
        velocity = tracking_velocity(state.physical)
        if self.cfg.reward.tracking_linear_frame == "body":
            return torch.cat(
                (body_planar_velocity(state.physical), velocity[:, 2:]), -1
            )
        return velocity

    def terrain_scan(self, state: TaskState, ground_z=None) -> Tensor:
        position, yaw = state.physical[:, POSE][:, :2], self.yaw(state)
        ground = self.surface_height(position) if ground_z is None else ground_z
        x, y = self.scan_points.unbind(-1)
        points = (
            torch.stack(
                (
                    yaw.cos()[:, None] * x - yaw.sin()[:, None] * y,
                    yaw.sin()[:, None] * x + yaw.cos()[:, None] * y,
                ),
                -1,
            )
            + position[:, None]
        )
        relief = (ground[:, None] - self.surface_height(points)).clamp(-1.2, 1.2)
        return self.base_height(state)[:, None] + relief

    def physical_features(self, state: TaskState) -> Tensor:
        return torch.cat(
            (state.physical[:, ROBOT_STATE], state.physical[:, self.auxiliary]), -1
        )

    @staticmethod
    def simulation_context(state: TaskState) -> Tensor:
        # MjLab位置动作还会减去encoder bias，因此它同时属于动力学和价值条件。
        return torch.cat(
            (
                state.context[:, :1],
                state.context[:, CONTEXT_COM],
                state.context[:, CONTEXT_ENCODER_BIAS],
            ),
            -1,
        )

    def model_input(self, state: TaskState, action: Tensor) -> Tensor:
        return self.model_input_from_scan(state, action, self.terrain_scan(state))

    def model_input_from_scan(
        self, state: TaskState, action: Tensor, scan: Tensor
    ) -> Tensor:
        """复用同一状态的地形扫描，保持模型输入顺序与梯度。"""
        return torch.cat(
            (
                self.physical_features(state),
                action,
                state.memory[:, PREVIOUS_ACTION],
                self.simulation_context(state),
                state.context[:, CONTEXT_DYNAMICS],
                scan,
            ),
            -1,
        )

    def supervised_model_input(
        self, state: TaskState, action: Tensor, recorded: TaskState
    ) -> Tensor:
        """参考监督使用记录pose处的地形relief，加上自回归预测的机身高度。"""
        recorded_relief = (
            (self.terrain_scan(recorded) - recorded.physical[:, HEIGHT]).half().float()
        )
        return self.supervised_model_input_from_relief(state, action, recorded_relief)

    def supervised_model_input_from_relief(
        self, state: TaskState, action: Tensor, recorded_relief: Tensor
    ) -> Tensor:
        """复用已按原边界量化的记录地形，只更新自回归高度。"""
        scan = recorded_relief + state.physical[:, HEIGHT]
        return torch.cat(
            (
                self.physical_features(state),
                action,
                state.memory[:, PREVIOUS_ACTION],
                self.simulation_context(state),
                state.context[:, CONTEXT_DYNAMICS],
                scan,
            ),
            -1,
        )

    def privileged(self, state: TaskState) -> Tensor:
        return self.privileged_from_scan(state, self.terrain_scan(state))

    def privileged_from_scan(self, state: TaskState, scan: Tensor) -> Tensor:
        """复用地形数值，价值分支仍只保留机身高度导数。"""
        phase = 2 * torch.pi * gait_phase(state, self.dt, self.cfg.reward.gait.period)
        heading_error = state.memory[:, HEADING_TARGET] - self.yaw(state)
        task_features = torch.cat(
            (
                phase.sin()[:, None],
                phase.cos()[:, None],
                heading_error.sin()[:, None],
                heading_error.cos()[:, None],
                state.memory[:, STANDING : FORWARD + 1],
                state.memory[:, CONTACT],
                state.memory[:, AIR_TIME],
                state.memory[:, CONTACT_TIME],
                state.memory[:, COMMAND_OVERRIDE, None],
                state.memory[:, PREVIOUS_PREVIOUS_ACTION],
            ),
            -1,
        )
        # 来源critic的relief不对位置／航向求导，但机身高度仍属于价值导数。
        scan = state.physical[:, HEIGHT] + (scan - state.physical[:, HEIGHT]).detach()
        return torch.cat(
            (
                # 自碰撞力仅供 XZ2 世界模型使用，Critic 保留来源的物理特征。
                state.physical[:, ROBOT_STATE],
                state.physical[:, AUXILIARY.start : SELF_COLLISION_FORCE.start],
                state.memory[:, PREVIOUS_ACTION],
                state.command,
                state.memory[:, COMMAND_TIMER, None],
                scan,
                self.simulation_context(state),
                task_features,
            ),
            -1,
        )

    def observe(self, state: TaskState, *, noisy: bool = False) -> Tensor:
        physical = state.physical
        observation = torch.cat(
            (
                physical[:, ANGULAR_BODY],
                physical[:, GRAVITY],
                physical[:, JOINT_OFFSET] + state.context[:, CONTEXT_ENCODER_BIAS],
                physical[:, JOINT_VELOCITY],
                state.memory[:, PREVIOUS_ACTION],
                state.command,
            ),
            -1,
        )
        if noisy and self.cfg.noise.add_noise:
            # 相位不采样噪声，保留旧45维本体输入相同的随机流。
            observation = (
                observation
                + (2 * torch.rand_like(observation) - 1) * self.noise_amplitude[:45]
            )
        if self.cfg.experiment.actor_phase:
            phase = (
                2 * torch.pi * gait_phase(state, self.dt, self.cfg.reward.gait.period)
            )
            moving = (
                state.command[:, :2].norm(dim=-1) + state.command[:, 2].abs()
                > self.cfg.reward.gait.command_threshold
            )
            phase_features = (
                torch.stack((phase.sin(), phase.cos()), -1) * moving[:, None]
            )
            observation = torch.cat((observation, phase_features), -1)
        return observation

    # ---------- 命令及确定性记忆 ----------

    def initialize_state(self, physical: Tensor, context: Tensor) -> TaskState:
        """重置命令及全部确定性记忆；接触计时与来源传感器一样从零开始。"""
        command, timer, heading, standing, forward = sample_commands(
            self.cfg.commands, context, physical[:, 72]
        )
        memory = physical.new_zeros((physical.shape[0], MEMORY_DIM))
        memory[:, COMMAND_TIMER] = timer
        memory[:, HEADING_TARGET] = heading
        memory[:, STANDING] = standing
        memory[:, FORWARD] = forward
        command = heading_command(
            self.cfg.commands, command, physical[:, 72], heading, standing, forward
        )
        return TaskState(physical, memory, command, context)

    def feet_height(self, physical):
        """按各脚世界位置查询表面，得到足球中心离地高度。"""
        feet = physical[:, FEET].reshape(-1, 4, 3)
        pose = physical[:, POSE]
        xy = (
            torch.stack(
                (
                    pose[:, 2:3].cos() * feet[..., 0]
                    - pose[:, 2:3].sin() * feet[..., 1],
                    pose[:, 2:3].sin() * feet[..., 0]
                    + pose[:, 2:3].cos() * feet[..., 1],
                ),
                -1,
            )
            + pose[:, None, :2]
        )
        base_ground = self.surface_height(pose[:, :2])
        return (
            physical[:, HEIGHT]
            + base_ground[:, None]
            + feet[..., 2]
            - self.surface_height(xy)
        )

    def advance(
        self,
        state: TaskState,
        action: Tensor,
        next_physical: Tensor,
        *,
        contact_times=None,
    ) -> TaskState:
        """真实端读取子步计时；想象端默认使用受监督接触概率。"""
        clock = state.memory[:, ELAPSED_TIME] + self.dt
        command, timer, heading, standing, forward = advance_commands(
            self.cfg.commands, state, next_physical, self.dt
        )
        if contact_times is None:
            contact = (
                next_physical[:, CONTACT_FOUND]
                if self.cfg.experiment.contact_source == "model"
                else torch.sigmoid(
                    (self.cfg.reward.gait.contact_height - self.feet_height(next_physical))
                    / self.cfg.reward.gait.contact_softness
                )
            )
            previous = state.memory[:, CONTACT]
            # 最大持续耦合：概率不变时不重复假设发生离地／触地，避免计时饱和。
            contact_stay = torch.minimum(previous, contact) / previous.clamp_min(1e-6)
            air_stay = torch.minimum(1 - previous, 1 - contact) / (
                1 - previous
            ).clamp_min(1e-6)
            air_time = air_stay * state.memory[:, AIR_TIME] + (1 - contact) * self.dt
            contact_time = (
                contact_stay * state.memory[:, CONTACT_TIME] + contact * self.dt
            )
        else:
            air_time, contact_time = contact_times
            contact = (contact_time > 0).to(next_physical.dtype)
        memory = torch.cat(
            (
                action,
                clock[:, None],
                timer[:, None],
                heading[:, None],
                standing.to(action.dtype)[:, None],
                forward.to(action.dtype)[:, None],
                contact,
                air_time,
                contact_time,
                state.memory[:, COMMAND_OVERRIDE, None],
                state.memory[:, PREVIOUS_ACTION],
            ),
            -1,
        )
        return TaskState(next_physical, memory, command, state.context)

    # ---------- 广义状态、残差积分与正运动学 ----------

    def generalized_state(self, state: TaskState, ground_z=None):
        """完整姿态来自四元数；局部速度在边界转换为参考实现的世界速度。"""
        physical = state.physical
        rotation = quat_to_mat(physical[:, self.root_quat])
        velocity = yaw_rotate_inverse(physical[:, VELOCITY_HEADING], -self.yaw(state))
        return (
            self.world_position(state, ground_z),
            rotation,
            velocity,
            mv3(rotation, physical[:, ANGULAR_BODY]),
            physical[:, JOINT_OFFSET] + self.default_joint_pos,
            physical[:, JOINT_VELOCITY],
        )

    def physical_state(self, generalized, auxiliary: Tensor, ground_z=None) -> Tensor:
        """从单一广义状态生成任务视图；auxiliary为不含足速的独立瞬时量。"""
        ground = (
            self.surface_height(generalized[0][:, :2]) if ground_z is None else ground_z
        )
        return self._physical_state_from_projection(
            generalized, auxiliary, ground, self._project_rotation(generalized[1])
        )

    @staticmethod
    def _project_rotation(rotation):
        """保留原四元数往返，只供同一步的两种状态视图共同使用。"""
        quaternion = mat_to_quat(rotation)
        rotation = quat_to_mat(quaternion)
        yaw = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
        return quaternion, rotation, yaw

    def _physical_state_from_projection(
        self, generalized, auxiliary, ground, projection
    ):
        """使用同一旋转投影生成物理视图，避免重复四元数往返。"""
        position, rotation, velocity, angular, joints, joint_velocity = generalized
        quaternion, rotation, yaw = projection
        height = position[:, 2:3] - ground.unsqueeze(-1)
        # 以根部为原点做同一棵FK，避免绝对位置较大时相减损失相对足端精度。
        limbs, feet_velocity = self.kinematics.forward(
            torch.zeros_like(position),
            rotation,
            velocity,
            angular,
            joints,
            joint_velocity,
        )
        relative = yaw_rotate_inverse(limbs, yaw[:, None]).flatten(1)
        return torch.cat(
            (
                height,
                -rotation[:, 2, :],
                yaw_rotate_inverse(velocity, yaw),
                mv3(rotation.transpose(-1, -2), angular),
                joints - self.default_joint_pos,
                joint_velocity,
                relative,
                position[:, :2],
                yaw[:, None],
                auxiliary[:, :12],
                feet_velocity[:, :, :2].flatten(1),
                auxiliary[:, 12:],
                quaternion,
            ),
            -1,
        )

    def independent_auxiliary(self, state: TaskState) -> Tensor:
        """瞬时加速度、接触与力等保留原标签；足速由速度运动学生成。"""
        return torch.cat(
            (
                state.physical[:, JOINT_ACCELERATION],
                state.physical[:, CONTACT_FOUND.start : self.physical_dim],
            ),
            -1,
        )

    def model_target(self, state: TaskState, next_state: TaskState) -> Tensor:
        """沿用BlinkMimic的速度增量与位置残差目标，附加XZ2独立辅助量。"""
        return torch.cat(
            (
                self.dynamics.target(
                    self.generalized_state(state), self.generalized_state(next_state)
                ),
                self.independent_auxiliary(next_state),
            ),
            -1,
        )

    def model_increment(self, state: TaskState, next_state: TaskState) -> Tensor:
        """普通物理增量只用于误差尺度统计，避免残差方差改变监督权重。"""
        return torch.cat(
            (
                self.dynamics.increments(
                    self.generalized_state(state), self.generalized_state(next_state)
                ),
                self.independent_auxiliary(next_state),
            ),
            -1,
        )

    @staticmethod
    def predicted_auxiliary(delta: Tensor) -> Tensor:
        """独立辅助头仅对接触logit取sigmoid，其余保持原量纲。"""
        return torch.cat(
            (
                delta[:, GENERALIZED_DELTA_DIM : MODEL_CONTACT.start],
                delta[:, MODEL_CONTACT].sigmoid(),
                delta[:, MODEL_CONTACT.stop :],
            ),
            -1,
        )

    def canonical_generalized(self, generalized, ground_z):
        """重放物理视图的数值边界，监督误差无需重建FK与足速。"""
        return self._canonical_generalized_from_projection(
            generalized, ground_z, self._project_rotation(generalized[1])
        )

    def _canonical_generalized_from_projection(self, generalized, ground_z, projection):
        """共享姿态投影，保留位置、角速度和关节位置的原数值往返。"""
        position, rotation, velocity, angular, joints, joint_velocity = generalized
        _, rotation, yaw = projection
        height = position[:, 2] - ground_z
        position = torch.cat((position[:, :2], (height + ground_z)[:, None]), -1)
        velocity = yaw_rotate_inverse(yaw_rotate_inverse(velocity, yaw), -yaw)
        angular = mv3(rotation, mv3(rotation.transpose(-1, -2), angular))
        joints = (joints - self.default_joint_pos) + self.default_joint_pos
        return position, rotation, velocity, angular, joints, joint_velocity

    def prepare_imagination(self, state: TaskState):
        """一次查询想象初始状态的根部地形高度。"""
        return self.surface_height(state.physical[:, POSE][:, :2])

    def integrate_imagination(
        self, state: TaskState, action: Tensor, delta: Tensor, ground_z
    ):
        """复用根部高度积分，下一状态只查询一次地形并返回缓存。"""
        del action
        generalized = self.dynamics.integrate(
            self.generalized_state(state, ground_z), delta[:, :GENERALIZED_DELTA_DIM]
        )
        next_ground_z = self.surface_height(generalized[0][:, :2])
        physical = self.physical_state(
            generalized, self.predicted_auxiliary(delta), next_ground_z
        )
        return physical, next_ground_z

    def integrate(self, state: TaskState, action: Tensor, delta: Tensor) -> Tensor:
        del action
        generalized = self.dynamics.integrate(
            self.generalized_state(state), delta[:, :GENERALIZED_DELTA_DIM]
        )
        return self.physical_state(generalized, self.predicted_auxiliary(delta))

    def model_error(
        self,
        current: TaskState,
        predicted: TaskState,
        target: TaskState,
        recorded_current: TaskState,
    ) -> Tensor:
        """按目标状态坐标监督广义物理误差；接触使用预测概率残差。"""
        del current, recorded_current
        return torch.cat(
            (
                self.dynamics.error(
                    self.generalized_state(predicted), self.generalized_state(target)
                ),
                self.independent_auxiliary(predicted)
                - self.independent_auxiliary(target),
            ),
            -1,
        )

    # ---------- 奖励、失败与稀有窗口 ----------

    def reward_terms(self, state, action, next_state, failure):
        return reference_reward_terms(self, state, action, next_state, failure)

    def reward(
        self, state: TaskState, action: Tensor, next_state: TaskState, failure: Tensor
    ) -> Tensor:
        return self.dt * sum(
            getattr(self.cfg.reward.scales, name) * value
            for name, value in self.reward_terms(
                state, action, next_state, failure
            ).items()
        )

    def hard_termination(self, state: TaskState) -> Tensor:
        return state.physical[:, 3] > -math.cos(self.cfg.reward.fall_angle)

    def soft_termination(self, state: TaskState) -> Tensor:
        tilt = torch.acos((-state.physical[:, 3]).clamp(-1 + 1e-4, 1 - 1e-4))
        probability = torch.sigmoid(
            (tilt - self.cfg.reward.fall_angle)
            / math.radians(self.cfg.reward.fall_softness_deg)
        )
        return probability

    def _replay_events(self, window):
        """完整窗口与延迟读取共用同一事件列定义。"""
        physical = torch.cat(
            (window.initial.physical[:, None], window.targets.physical), 1
        )
        return self._events_from_features(
            physical[..., self.replay_feature_indices], window.valid
        )

    @staticmethod
    def _events_from_features(features, valid):
        feet = features[..., 1:13].reshape(*features.shape[:-1], 4, 3)
        height = features[..., :1] + feet[..., 2]
        contact = height < 0.035
        flight = ~contact.any(-1)
        changes = (contact[:, 1:] != contact[:, :-1]).sum(-1)
        hard_motion = features[..., 13].abs() > 0.6
        return changes, flight, hard_motion, ~valid[:, -1]

    @staticmethod
    def _selection_from_events(events):
        changes, flight, hard_motion, falls = events
        priority = (
            changes.sum(-1).float() + flight.sum(-1).float() + 4.0 * falls.float()
        )
        worthy = (flight.sum(-1) >= 2) | hard_motion.any(-1) | falls
        return priority, worthy

    def replay_selection(self, window):
        """优先级与归档标记只计算一次接触、飞行与跌倒。"""
        return self._selection_from_events(self._replay_events(window))

    def replay_selection_from_features(self, features, valid):
        """候选只读取十四列评分，保留原先优先级和归档公式。"""
        return self._selection_from_events(self._events_from_features(features, valid))

    def replay_priority(self, window) -> Tensor:
        return self.replay_selection(window)[0]

    def archive_worthy(self, window) -> Tensor:
        return self.replay_selection(window)[1]
